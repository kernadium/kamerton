function test_initialization_input(seed = 0)
    payload = initialization_input_bytes(seed)
    return decode_initialization_input(
        payload;
        expected_byte_count = length(payload),
        expected_sha256 = initialization_input_sha256(payload),
    )
end

function test_initialization_record(
    model;
    seed = 0,
    optimizer = nothing,
    parameters = nothing,
)
    input = test_initialization_input(seed)
    parameters = parameters === nothing ? initialize_parameters(model, input) : parameters
    parameter_bytes = write_tensor_pack(Kamerton._engine_state_records(parameters))
    parameter_reference = InitializationArtifactReference(
        name = "initial_parameters",
        path = "initial.parameters.tensorpack",
        byte_count = length(parameter_bytes),
        sha256 = bytes2hex(Kamerton.sha256(parameter_bytes)),
    )
    state_reference = if optimizer === nothing
        nothing
    else
        state = create_state(optimizer, model, parameters)
        bytes = write_tensor_pack(Kamerton._optimizer_state_records(state, model))
        InitializationArtifactReference(
            name = "initial_optimizer_state_tensorpack",
            path = "initial.optimizer.tensorpack",
            byte_count = length(bytes),
            sha256 = bytes2hex(Kamerton.sha256(bytes)),
        )
    end
    configuration = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = nothing,
        optimizer_configuration = optimizer,
        execution_configuration = ExecutionConfiguration(
            engine_id = "none",
            backend_id = "none",
            provider_id = "none",
            configuration_id = "initialization_fixture",
            target_id = "native",
            device_id = "cpu",
            master_dtype = :fp32,
            compute_dtype = :fp32,
            accumulation_dtype = :fp32,
            storage_dtype = :fp32,
            materialization_permission = "none",
        ),
    )
    return initialization_record(
        configuration,
        input,
        parameter_reference,
        parameters.parameter_generation_id.value,
        state_reference,
    )
end
