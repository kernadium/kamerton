function assert_residual_normalization_storage(backend)
    @testset "Should keep RMS statistics in FP32 and round the residual sum once when a BF16 block runs" begin
        # Given: row [3, 4] has mean square 12.5; epsilon 3.5 makes the inverse RMS exactly 1/4.
        # The two residual additions are ties with opposite even neighbours.
        place(values) = Kamerton.backend_array(backend, values)
        residual = place(Array(reinterpret(Core.BFloat16, UInt16[0x4040 0x4080; 0 0x4000])))
        scale = place(Float32[2, 0.5])
        inverse_rms = place(Float32[0.25, 0.5])
        incoming =
            place(Array(reinterpret(Core.BFloat16, UInt16[0x3f80 0x4000; 0x4040 0x4080])))
        tie_base = place(Array(reinterpret(Core.BFloat16, UInt16[0x3f80 0x3f81])))
        tie_delta = place(Array(reinterpret(Core.BFloat16, UInt16[0x3b80 0x3b80])))
        enzyme = Base.get_extension(Kamerton, :KamertonEnzymeExt)

        # When: evaluate the graph's actual residual addition, normalization and cached reverse.
        function evaluate(stream, scale, inverse_rms, incoming, tie_base, tie_delta)
            stats = Kamerton.compute_rms_norm_with_stats(stream, scale, 3.5f0)
            input_gradient, scale_gradient = enzyme._compute_enzyme_stage_rms_norm_vjp(
                stream,
                scale,
                inverse_rms,
                incoming,
            )
            return (
                stats.mean_square,
                stats.inverse_root_mean_square,
                stats.normalized,
                input_gradient,
                scale_gradient,
                Kamerton.compute_residual(tie_base, tie_delta),
            )
        end
        execute = Kamerton.backend_compile_step(backend, evaluate)
        result = Kamerton.backend_execution_scope(backend) do
            execute(residual, scale, inverse_rms, incoming, tie_base, tie_delta)
        end

        # Then: the first row has exact statistics. Both rows use the supplied inverse in reverse.
        mean_square, calculated_inverse, normalized, input_gradient, scale_gradient, added =
            map(value -> Kamerton.backend_to_host(backend, value), result)
        @test eltype(mean_square) === eltype(calculated_inverse) === Float32
        @test reinterpret(UInt32, first(mean_square)) == 0x41480000
        @test reinterpret(UInt32, first(calculated_inverse)) == 0x3e800000
        @test eltype(normalized) ===
              eltype(input_gradient) ===
              eltype(added) ===
              Core.BFloat16
        @test reinterpret(UInt16, normalized)[1, :] == UInt16[0x3fc0, 0x3f00]
        @test reinterpret(UInt16, input_gradient) == UInt16[0x3e88 0xbd80; 0x4040 0x3f00]
        @test eltype(scale_gradient) === Float32 && scale_gradient == Float32[0.75, 6]
        @test reinterpret(UInt16, added) == UInt16[0x3f80 0x3f82]
        @test reinterpret(UInt16, Kamerton.backend_to_host(backend, tie_base)) ==
              UInt16[0x3f80 0x3f81]
    end
end
