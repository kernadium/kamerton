function assert_corrected_moment_overflow(backend)
    @testset "Should reject bias correction overflow only for an active optimizer lane when the saved values are finite" begin
        # Given: multiplying the largest finite FP32 moment by 0.95 is finite, but
        # dividing that candidate by the first step's 0.05 correction overflows.
        place(values) = Kamerton.backend_array(backend, values)
        initial = place(Float32[1])
        old_second = place(Float32[floatmax(Float32)])
        first_product, second_product = place(Float32[0.9]), place(Float32[0.95])
        function update(initial, old_second, first_product, second_product, active)
            return Kamerton.compute_adamw_update(
                initial,
                initial,
                initial,
                old_second,
                first_product,
                second_product,
                active;
                beta_one = 0.9f0,
                beta_two = 0.95f0,
                learning_rate = 0.01f0,
                optimizer_epsilon = 1.0f-8,
                decay_multiplier = 1.0f0,
            )
        end
        execute = Kamerton.backend_compile_step(backend, update)
        for active in (true, false)
            # When: the only difference between these two calls is whether the lane is frozen.
            observed = Kamerton.backend_execution_scope(backend) do
                execute(initial, old_second, first_product, second_product, place(Bool[active]))
            end
            host(value) = Kamerton.backend_to_host(backend, value)
            # Then: inspecting just the stored numbers would miss the live-lane failure.
            @test Bool(host(observed.all_finite)) == !active
            @test host(observed.parameters) == Float32[1]
            @test all(isfinite, host(observed.first_moments))
            @test all(isfinite, host(observed.second_moments))
            if !active
                @test host(observed.first_moments) == Float32[1]
                @test host(observed.second_moments) == Float32[floatmax(Float32)]
            end
            @test host(old_second) == Float32[floatmax(Float32)]
        end
    end
end

"""Run the actual codec and whole-block freeze selection on the supplied backend."""
function compiled_codec_observation(backend, signed)
    function observe(values, table, active, old_codes, old_scales)
        encoded_codes, encoded_scales = Kamerton.compute_q8_encode(values, table, signed)
        codes, scales = Kamerton.compute_q8_select_blocks(
            active,
            old_codes,
            old_scales,
            encoded_codes,
            encoded_scales,
        )
        return (
            codes,
            scales,
            Kamerton.compute_q8_decode(codes, scales, table),
            Kamerton.compute_q8_storage_valid(codes, scales, signed),
        )
    end
    program = Kamerton.backend_compile_step(backend, observe)
    return function (inputs...)
        placed = map(value -> Kamerton.backend_array(backend, Array(value)), inputs)
        observed = Kamerton.backend_execution_scope(backend) do
            program(placed...)
        end
        return map(value -> Kamerton.backend_to_host(backend, value), observed)
    end
end

function assert_q8_extent_matches_scalar(observe, kind, table, zero_code, count)
    offset = kind === :first ? 4 : 0
    values = Float32[(i % 9 - offset) / 8 for i = 1:count]
    codes, scales, decoded, valid = observe(
        values,
        table,
        trues(count),
        fill(zero_code, count),
        zeros(Float32, cld(count, 256)),
    )
    @test Bool(valid)
    for (block, start) in enumerate(1:256:count)
        rows = start:min(count, start+255)
        expected_codes, expected_scale = Kamerton._encode_q8_block(kind, values[rows])
        @test codes[rows] == expected_codes
        @test scales[block] === expected_scale
        @test reinterpret(UInt32, decoded[rows]) == reinterpret(
            UInt32,
            Kamerton._decode_q8_block(kind, expected_codes, expected_scale),
        )
    end
end

function assert_blockwise_codec_edges(backend, extents)
    @testset "Should preserve exact moment codes at partial blocks, ties and frozen blocks when the codec runs [$kind]" for kind in
                                                                                                                            (
        :first,
        :second,
    )
        signed = kind === :first
        table = collect(Kamerton._q8_codebooks()[signed ? 1 : 2])
        observe = compiled_codec_observation(backend, signed)
        zero_code = signed ? UInt8(127) : UInt8(0)
        # Given: both full and partial blocks and the independently implemented scalar encoder.
        for count in extents
            assert_q8_extent_matches_scalar(observe, kind, table, zero_code, count)
        end
        # When: a one-element tail becomes zero while a complete block is frozen.
        prior_codes = fill(signed ? UInt8(0) : UInt8(255), 257)
        codes, scales, _, valid = observe(
            fill(-0.0f0, 257),
            table,
            vcat(falses(256), true),
            prior_codes,
            Float32[2, 2],
        )
        @test Bool(valid) && codes[1:256] == prior_codes[1:256]
        @test scales[1] === 2.0f0 && scales[2] === 0.0f0 && last(codes) == zero_code

        # Then: an exactly representable midpoint chooses the lower code, not its neighbour.
        lower = findfirst(1:255) do index
            mean = (Float64(table[index]) + Float64(table[index+1])) / 2
            Float64(Float32(mean)) == mean
        end
        @test lower !== nothing
        midpoint = Float32((Float64(table[lower]) + Float64(table[lower+1])) / 2)
        tied, _, _, valid =
            observe(Float32[midpoint, 1], table, trues(2), zeros(UInt8, 2), Float32[0])
        @test Bool(valid) && first(tied) == UInt8(lower - 1)
    end
end
