function expected_two_block_outputs(tensor, loss_kind, use_bias)
    expected_word = use_bias ? UInt16(0x3f40) : UInt16(0x3f00)
    expected_loss =
        loss_kind === :softmax_cross_entropy ? 0.0f0 : use_bias ? 0.5625f0 : 0.25f0
    expected = Dict(
        "output" => tensor(
            "output",
            Kamerton.BF16,
            (2, 1),
            reinterpret(UInt8, fill(expected_word, 2)),
        ),
    )
    loss_kind === nothing || (
        expected["loss"] =
            tensor("loss", Kamerton.FP32, (), reinterpret(UInt8, [expected_loss]))
    )
    return expected
end

"""Two zero gates leave both residuals equal to one. The head returns 1/2 plus its bias."""
function two_block_prediction_fixture(execution, loss_kind, use_bias)
    model = ModelConfiguration(
        input_width = 1,
        model_width = 1,
        intermediate_width = 1,
        block_count = 2,
        output_width = 1,
        output_bias = use_bias,
        rms_epsilon = 3.0,
    )
    configuration = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = WorkloadConfiguration(
            batch_size = 2,
            loss_identity = loss_kind,
        ),
        optimizer_configuration = nothing,
        execution_configuration = execution,
    )
    function parameter_value(_model, descriptor, _offset)
        descriptor.graph_role === :block_gate_projection_weight && return 0.0f0
        descriptor.graph_role === :output_projection_bias && return 0.25f0
        return 1.0f0
    end
    parameters = Kamerton._initialize_parameters(model, parameter_value)
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    tensor(name, dtype, shape, bytes) = write_tensor_pack((
        TensorRecord(; name, dtype, shape, payload = Vector{UInt8}(bytes)),
    ))
    rows = Any[
        (
            "parameters",
            pack,
            "parameters.tensorpack",
            write_tensor_pack(Kamerton._engine_state_records(parameters)),
        ),
        (
            "input",
            pack,
            "input.tensorpack",
            tensor("input", Kamerton.FP32, (2, 1), reinterpret(UInt8, Float32[1, 1])),
        ),
    ]
    outputs = [("output", pack)]
    if loss_kind !== nothing
        dtype, shape =
            loss_kind === :mean_squared_error ? (Kamerton.FP32, (2, 1)) :
            (Kamerton.UINT32, (2,))
        push!(
            rows,
            (
                "target",
                pack,
                "target.tensorpack",
                tensor("target", dtype, shape, zeros(UInt8, 8)),
            ),
        )
        push!(outputs, ("loss", pack))
    end
    request, payloads = _shipping_wire_request(
        "forward",
        execution,
        Kamerton._parse_json(serialize_configuration(configuration)),
        rows,
        _shipping_output_decls(outputs),
    )
    expected = expected_two_block_outputs(tensor, loss_kind, use_bias)
    return (; configuration, parameters, request, payloads, expected)
end

function assert_two_block_forward_reports(executor, execution)
    @testset "Should publish the exact output and only the requested loss when two zero-gate blocks run [$loss/$bias]" for loss in
                                                                                                                           (
            nothing,
            :mean_squared_error,
            :softmax_cross_entropy,
        ),
        bias in (false, true)
        # Given: fixed full-model parameters, not values produced by a second implementation.
        fixture = two_block_prediction_fixture(execution, loss, bias)
        # When: exercise the ordinary public request and publication schema.
        result = _shipping_exec(executor, fixture.request, fixture.payloads)
        # Then: authenticate all members, their tensor types and shapes, and their exact bytes.
        @test result.exit_code == 0
        @test Kamerton._authenticate_runner_result(fixture.request, result, nothing) ===
              nothing
        @test Dict(
            out.reference.name => Kamerton._runner_bytes(out.bytes) for
            out in result.outputs
        ) == fixture.expected
    end
end

function assert_loaded_model_independence(backend, execution)
    @testset "Should keep the first loaded model usable when another model has a different output bias" begin
        # Given: two registries for the same shape but different parameters.
        first = two_block_prediction_fixture(execution, nothing, true)
        revised = Kamerton._parameter_registry_from_values(
            first.configuration.model_configuration,
            Vector{Float32}[
                entry.descriptor.graph_role === :output_projection_bias ? Float32[0.5] :
                parameter_values(entry) for entry in first.parameters
            ],
        )
        original =
            Kamerton.compute_load_prediction(backend, first.configuration, first.parameters)
        changed = Kamerton.compute_load_prediction(backend, first.configuration, revised)
        input = fill(reinterpret(Core.BFloat16, UInt16(0x3f80)), 2, 1)
        # When: alternate loaded owners and keep the result returned by the first call.
        retained = Kamerton.compute_predict!(original, input)
        replaced = Kamerton.compute_predict!(changed, input)
        repeated = Kamerton.compute_predict!(original, input)
        # Then: outputs, parameter owners, and completion counts belong to their own model.
        @test original.params !== changed.params
        @test reinterpret(UInt16, Array(replaced)) == fill(UInt16(0x3f80), 2, 1)
        @test reinterpret(UInt16, Array(retained)) ==
              reinterpret(UInt16, Array(repeated)) ==
              fill(UInt16(0x3f40), 2, 1)
        @test original.completed_count == 2 && changed.completed_count == 1
    end
end
