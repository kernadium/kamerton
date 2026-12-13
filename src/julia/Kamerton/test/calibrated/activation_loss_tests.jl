"""Differentiate the graph's actual output loss, as cached backward does."""
function loss_gradient_observation(output, target, kind)
    enzyme = Base.get_extension(Kamerton, :KamertonEnzymeExt)
    return enzyme._compute_output_loss_gradient(output, target, kind)
end

function assert_activation_loss_storage(backend)
    @testset "Should preserve the BF16 activation and gradient stores when graph gates and losses run" begin
        # Given: selecting the first of two close logits distinguishes FP32 probabilities
        # from prematurely rounded BF16 probabilities. The other examples have exact answers.
        place(values) = Kamerton.backend_array(backend, values)
        bf16(words) = place(Array(reinterpret(Core.BFloat16, words)))
        host(value) = Kamerton.backend_to_host(backend, value)
        logits = bf16(UInt16[0 0xbec0])
        classes = place(Float32[1 0])
        prediction = bf16(UInt16[0x3f80 0x4040])
        target = bf16(UInt16[0 0x3f80])
        gates = bf16(UInt16[0xbf80 0 0x3f80])
        up = bf16(fill(UInt16(0x3f80), 1, 3))
        incoming = bf16(fill(UInt16(0x4040), 1, 3))
        separated = place(Float32[0 -200; -200 0])
        off_maximum = place(Float32[0 1; 0 1])
        enzyme = Base.get_extension(Kamerton, :KamertonEnzymeExt)

        # When: the compiled route runs the same loss and SwiGLU reverse operations as training.
        function evaluate(classification, regression, gate_inputs, distant_classes)
            logits, classes = classification
            prediction, target = regression
            gates, up, incoming = gate_inputs
            cross_entropy, ce_gradient =
                loss_gradient_observation(logits, classes, Val(:softmax_cross_entropy))
            mse, mse_gradient = loss_gradient_observation(prediction, target, Val(:mse))
            _, gate_gradient = enzyme._compute_enzyme_stage_swiglu_vjp(up, gates, incoming)
            return (
                cross_entropy,
                ce_gradient,
                mse,
                mse_gradient,
                Kamerton.compute_swiglu(up, gates),
                gate_gradient,
                Kamerton.compute_softmax_ce_loss(distant_classes...),
            )
        end
        execute = Kamerton.backend_compile_step(backend, evaluate)
        results = Kamerton.backend_execution_scope(backend) do
            execute(
                (logits, classes),
                (prediction, target),
                (gates, up, incoming),
                (separated, off_maximum),
            )
        end
        cross_entropy, ce_gradient, mse, mse_gradient, gated, gate_gradient, distant_loss =
            map(host, results)

        # Then: there is no bound here for the close-logit loss, only for the stored gradients.
        @test cross_entropy isa Float32 && isfinite(cross_entropy)
        @test eltype(ce_gradient) === Core.BFloat16
        @test reinterpret(UInt16, ce_gradient) == UInt16[0xbed1 0x3ed1]
        @test mse === 2.5f0
        @test eltype(mse_gradient) === Core.BFloat16
        @test reinterpret(UInt16, mse_gradient) == UInt16[0x3f80 0x4000]
        @test reinterpret(UInt16, gated) == UInt16[0xbe8a 0x0000 0x3f3b]
        @test reinterpret(UInt16, gate_gradient[1, 2]) == 0x3fc0
        @test distant_loss === 100.0f0
    end
    assert_rectangular_loss_axes(backend)
end

function assert_rectangular_loss_axes(backend)
    @testset "Should retain every row and the unpadded mean when a loss has 17 samples and 37 outputs" begin
        # Given: neither axis is a tile multiple; the last row changes the regression mean from 37 to 592.
        batch, width = 17, 37
        predicted = zeros(Float32, batch, width)
        logits = zeros(Float32, batch, width)
        classes = zeros(Float32, batch, width)
        for row = 1:batch
            peak = row == batch ? width : 2 * row
            predicted[row, peak] = row == batch ? 592.0f0 : -37.0f0
            logits[row, :] .= -Float32(row)
            logits[row, peak] += 136.0f0
            classes[row, row % 3 == 0 ? 1 : peak] = 1.0f0
        end
        place(values) = Kamerton.backend_array(backend, values)
        function observe(prediction, logits, target)
            zero_target = Kamerton.compute_zeros_like(prediction)
            return (
                fill(Kamerton.compute_mse_loss(prediction, zero_target)),
                Kamerton._compute_per_sample_losses(prediction, zero_target, Val(:mse)),
                fill(Kamerton.compute_softmax_ce_loss(logits, target)),
                Kamerton._compute_per_sample_losses(
                    logits,
                    target,
                    Val(:softmax_cross_entropy),
                ),
            )
        end
        # When: evaluate the same rectangular batch in each activation type.
        execute = Kamerton.backend_compile_step(backend, observe)
        for storage in (Float32, Core.BFloat16)
            prediction = place(Kamerton.compute_cast(storage, predicted))
            scores = place(Kamerton.compute_cast(storage, logits))
            target = place(classes)
            results = Kamerton.backend_execution_scope(backend) do
                execute(prediction, scores, target)
            end
            mse, mse_rows, cross_entropy, entropy_rows =
                map(value -> Kamerton.backend_to_host(backend, value), results)
            # Then: all 17 row losses contribute, even in the final partial tile.
            @test only(mse) === 592.0f0
            @test mse_rows == vcat(fill(37.0f0, 16), 9472.0f0)
            # exp(-136) rounds to zero in FP32. Exactly five rows select a nonmaximum.
            @test only(cross_entropy) === 40.0f0
            @test entropy_rows == Float32[row % 3 == 0 ? 136 : 0 for row = 1:batch]
        end
    end
end
