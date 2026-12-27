"""Check the BF16 words at the actual dense and gated-activation stores of this backend."""
function assert_single_store_rounding(backend)
    @testset "Should round BF16 once when dense and gated stages run on $backend" begin
        # Given: exact BF16 inputs for which rounding an intermediate changes the answer.
        place_words(words) =
            Kamerton.backend_array(backend, Array(reinterpret(Core.BFloat16, words)))
        stored_word(value) =
            only(reinterpret(UInt16, Kamerton.backend_to_host(backend, value)))
        forward_up = place_words(fill(0x3f81, 1, 1))
        gate = place_words(fill(0x3f80, 1, 1))
        backward_up = place_words(fill(0x4109, 1, 1))
        incoming_gradient = place_words(fill(0x3fce, 1, 1))
        input = place_words(UInt16[0xbdf7 0xbe75 0x3de4])
        master_weights = Kamerton.backend_array(
            backend,
            reinterpret.(Float32, UInt32[0x40140000 0xbfb70000 0xbf5c0000]),
        )
        master_bias = Kamerton.backend_array(backend, Float32[1/8192]) # BF16 word 3900
        enzyme = Base.get_extension(Kamerton, :KamertonEnzymeExt)
        backward_swiglu = enzyme._compute_enzyme_stage_swiglu_vjp

        # When: execute the ordinary forward, cached reverse and dense stages.
        function evaluate(up, gate_value, reverse_up, incoming, inputs, weights, bias)
            derivatives = backward_swiglu(reverse_up, gate_value, incoming)
            return (
                Kamerton.compute_swiglu(up, gate_value),
                derivatives...,
                Kamerton.compute_dense(backend, inputs, weights, bias),
                Kamerton.compute_dense(backend, inputs, weights, nothing),
            )
        end
        run = Kamerton.backend_compile_step(backend, evaluate)
        activation, up_gradient, gate_gradient, biased, unbiased =
            Kamerton.backend_execution_scope(backend) do
                run(
                    forward_up,
                    gate,
                    backward_up,
                    incoming_gradient,
                    input,
                    master_weights,
                    master_bias,
                )
            end

        # Then: an extra SiLU store gives 3f3c; rounding the dot before bias gives bd04.
        @test stored_word(activation) == 0x3f3d
        @test stored_word(up_gradient) == 0x3f97
        @test stored_word(gate_gradient) == 0x414d
        @test stored_word(biased) == 0xbd05
        @test stored_word(unbiased) == 0xbd05
        @test stored_word(forward_up) == 0x3f81
        @test stored_word(gate) == 0x3f80
        @test stored_word(incoming_gradient) == 0x3fce
    end
    assert_nearest_even_activation_store(backend)
    assert_shared_activation_gradient_store(backend)
    assert_weight_store(backend)
    assert_reduced_parameter_gradient_storage(backend)
    assert_absent_output_bias_gradient(backend)
end

"""Return FP32 values around every BF16 word and the word that nearest-even rounding stores."""
function activation_store_cases()
    values, expected_words = Float32[], UInt16[]
    for word = UInt32(0x0000):UInt32(0xffff), dropped in (0x0000, 0x7fff, 0x8000, 0x8001)
        value = reinterpret(Float32, (word << 16) | dropped)
        rounds_up = dropped > 0x8000 || (dropped == 0x8000 && isodd(word))
        push!(values, value)
        push!(expected_words, isnan(value) ? 0x7fc0 : UInt16(word + rounds_up))
    end
    return values, expected_words
end

function assert_nearest_even_activation_store(backend)
    @testset "Should store the nearest even BF16 word when an activation is any BF16 value or lies around a tie on $backend" begin
        # Given: every BF16 word with four lower halves: zero, just below the tie, the tie and
        # just above it. Integer arithmetic on the word gives the answer.
        values, expected_words = activation_store_cases()
        placed = Kamerton.backend_array(backend, reshape(values, :, 4))

        # When: the backend stores them as one activation.
        store = Kamerton.backend_compile_step(
            backend,
            activation -> Kamerton.compute_activation_store(Core.BFloat16, activation),
        )
        stored = Kamerton.backend_execution_scope(backend) do
            Kamerton.backend_to_host(backend, store(placed))
        end

        # Then: zero signs, subnormals and infinities keep their words; NaN only stays NaN.
        @test eltype(stored) === Core.BFloat16
        stored_words = map(vec(reinterpret(UInt16, stored))) do word
            (word & 0x7fff) > 0x7f80 ? 0x7fc0 : word
        end
        @test count(stored_words .!= expected_words) == 0
    end
end

"""Two layers read one stored activation; their weights are the gradients they send back."""
function two_reader_loss(inputs, gain, first_weights, second_weights)
    stored = Kamerton.compute_activation_store(Core.BFloat16, inputs .* gain)
    return sum(Kamerton.compute_cast(Float32, stored) .* first_weights) +
           sum(Kamerton.compute_cast(Float32, stored) .* second_weights)
end

function assert_shared_activation_gradient_store(backend)
    @testset "Should round each reader's gradient and their sum to BF16 when two layers read one activation on $backend" begin
        # Given: gradients in steps of the BF16 spacing above one. Rounded first, the rows sum to
        # the ties 2 + 3 steps and 2 + 1 step; unrounded sums would both store 2 + 2 steps.
        spacing = 2.0f0^-7
        place(values) = Kamerton.backend_array(backend, reshape(values, 2, 1))
        first_weights = place(Float32[1+1.6f0*spacing, 1+1.4f0*spacing])
        second_weights = place(Float32[1+0.6f0*spacing, 1+0.4f0*spacing])
        inputs = place(Float32[1, 1])
        gain = place(fill(1 + 2.0f0^-17, 2))
        enzyme = Base.get_extension(Kamerton, :KamertonEnzymeExt)

        # When: differentiate the store and the FP32 product in front of it.
        function reverse_readers(inputs, gain, first_weights, second_weights)
            return enzyme._compute_stage_vjp2(
                two_reader_loss,
                inputs,
                zero(inputs),
                gain,
                zero(gain),
                first_weights,
                second_weights,
            )
        end
        execute = Kamerton.backend_compile_step(backend, reverse_readers)
        input_gradient, gain_gradient = Kamerton.backend_execution_scope(backend) do
            execute(inputs, gain, first_weights, second_weights)
        end

        # Then: the unit inputs show the stored sums 2 + 4 steps and 2. The other gradient is
        # their FP32 product with the gain, whose low bits no further store may remove.
        words(values) = vec(reinterpret(UInt32, Kamerton.backend_to_host(backend, values)))
        @test words(gain_gradient) == UInt32[0x40020000, 0x40000000]
        @test words(input_gradient) == UInt32[0x40020041, 0x40000040]
    end
end

function assert_absent_output_bias_gradient(backend)
    @testset "Should compute finite weight and input gradients when an absent bias sum would overflow" begin
        # Given: two equal finite cotangents cancel in the weight gradient, but not in a bias gradient.
        place_words(words) =
            Kamerton.backend_array(backend, Array(reinterpret(Core.BFloat16, words)))
        inputs = place_words(reshape(UInt16[0x3f80, 0xbf80], 2, 1))
        large_gradient = place_words(fill(UInt16(0x7f16), 2, 1))
        weights = Kamerton.backend_array(backend, zeros(Float32, 1, 1))
        enzyme = Base.get_extension(Kamerton, :KamertonEnzymeExt)
        function reverse_head(inputs, weights, incoming)
            gradients =
                enzyme._compute_enzyme_stage_linear_vjp(backend, inputs, weights, incoming)
            absent = enzyme._compute_enzyme_output_bias_vjp(nothing, incoming)
            isnothing(absent) || error("a bias-free head returned a bias gradient")
            return gradients
        end
        # When: differentiate a zero-weight output head with no bias parameter.
        execute = Kamerton.backend_compile_step(backend, reverse_head)
        input_gradient, weight_gradient = Kamerton.backend_execution_scope(backend) do
            execute(inputs, weights, large_gradient)
        end
        # Then: the actual gradients are zero even though summing the absent bias would overflow.
        one_gradient = reinterpret(Float32, UInt32(0x7f160000))
        @test isfinite(one_gradient) && isinf(one_gradient + one_gradient)
        host_gradient = Kamerton.backend_to_host(backend, input_gradient)
        @test eltype(host_gradient) === Core.BFloat16 && size(host_gradient) == (2, 1)
        @test all(word -> word in (0x0000, 0x8000), reinterpret(UInt16, host_gradient))
        @test iszero(only(Kamerton.backend_to_host(backend, weight_gradient)))
    end
end

function assert_reduced_parameter_gradient_storage(backend)
    @testset "Should retain FP32 parameter gradients and BF16 activation gradients when dense and RMSNorm reduce three rows" begin
        # Given: exact BF16 values for which rounding either reduction loses low bits.
        input_words = reshape(UInt16[0x4014, 0xbfb7, 0xbf5c], 3, 1)
        gradient_words = reshape(UInt16[0xbdf7, 0xbe75, 0x3de4], 3, 1)
        place(words) =
            Kamerton.backend_array(backend, Array(reinterpret(Core.BFloat16, words)))
        inputs, incoming = place(input_words), place(gradient_words)
        weights = Kamerton.backend_array(backend, Float32[1;;])
        unit_vector = Kamerton.backend_array(backend, Float32[1])
        inverse_rms = Kamerton.backend_array(backend, ones(Float32, 3))
        enzyme = Base.get_extension(Kamerton, :KamertonEnzymeExt)

        # When: run the cached training step's reductions with an exact unit scale and inverse RMS.
        function reduce_gradients(inputs, weights, unit_vector, inverse_rms, incoming)
            input_gradient, weight_gradient =
                enzyme._compute_enzyme_stage_linear_vjp(backend, inputs, weights, incoming)
            bias_gradient = enzyme._compute_enzyme_output_bias_vjp(unit_vector, incoming)
            _, scale_gradient = enzyme._compute_enzyme_stage_rms_norm_vjp(
                inputs,
                unit_vector,
                inverse_rms,
                incoming,
            )
            return input_gradient, weight_gradient, bias_gradient, scale_gradient
        end
        execute = Kamerton.backend_compile_step(backend, reduce_gradients)
        result = Kamerton.backend_execution_scope(backend) do
            execute(inputs, weights, unit_vector, inverse_rms, incoming)
        end

        # Then: a unit weight passes the incoming gradient unchanged. Neither parameter
        # reduction may cross the BF16 store used for the input gradient.
        input_gradient, weight_gradient, bias_gradient, scale_gradient =
            map(value -> Kamerton.backend_to_host(backend, value), result)
        @test eltype(input_gradient) === Core.BFloat16
        @test reinterpret(UInt16, input_gradient) == gradient_words
        @test eltype(weight_gradient) === Float32 && size(weight_gradient) == (1, 1)
        @test reinterpret(UInt32, only(weight_gradient)) == 0xbd052800
        @test eltype(bias_gradient) === Float32 && size(bias_gradient) == (1,)
        @test reinterpret(UInt32, only(bias_gradient)) == 0xbe7e8000
        @test eltype(scale_gradient) === Float32 && size(scale_gradient) == (1,)
        @test reinterpret(UInt32, only(scale_gradient)) == 0xbd052800
        @test reinterpret(UInt16, Kamerton.backend_to_host(backend, inputs)) == input_words
        @test reinterpret(UInt16, Kamerton.backend_to_host(backend, incoming)) ==
              gradient_words
    end
end

"""A product with rounded weights; the other factor is the gradient of those weights."""
rounded_weight_loss(weights, cotangents) =
    sum(Kamerton.compute_param_quantize_f32(Core.BFloat16, weights) .* cotangents)

function assert_weight_store(backend)
    @testset "Should round a weight to BF16 with its zero sign and return its gradient unrounded when a product reads it on $backend" begin
        # Given: both zeros, a value above a tie and an odd and an even tie. No cotangent is a
        # BF16 value.
        place(values) = Kamerton.backend_array(backend, values)
        words(values) = reinterpret(UInt32, Kamerton.backend_to_host(backend, values))
        weight_words = UInt32[0x80000000, 0x00000000, 0x3f808001, 0xbf818000, 0x3f828000]
        cotangent_words = UInt32[0x3f800001, 0xbf7fffff, 0x40490fdb, 0x3eaaaaab, 0xc02df854]
        weights = place(Array(reinterpret(Float32, weight_words)))
        cotangents = place(Array(reinterpret(Float32, cotangent_words)))
        enzyme = Base.get_extension(Kamerton, :KamertonEnzymeExt)

        # When: round the weights, and differentiate a product with the rounded weights.
        function round_and_reverse(weights, cotangents)
            rounded = Kamerton.compute_param_quantize_f32(Core.BFloat16, weights)
            gradient, _ = enzyme._compute_stage_vjp2(
                rounded_weight_loss,
                weights,
                zero(weights),
                cotangents,
                zero(cotangents),
            )
            return rounded, gradient
        end
        execute = Kamerton.backend_compile_step(backend, round_and_reverse)
        rounded, gradient = Kamerton.backend_execution_scope(backend) do
            execute(weights, cotangents)
        end

        # Then: ties go to the even word, and every gradient word arrives as it was sent.
        @test words(rounded) ==
              UInt32[0x80000000, 0x00000000, 0x3f810000, 0xbf820000, 0x3f820000]
        @test words(gradient) == cotangent_words
    end
end
