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
    assert_reduced_parameter_gradient_storage(backend)
    assert_absent_output_bias_gradient(backend)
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
