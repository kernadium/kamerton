# Existing backend-neutral authenticated request/value fixtures; no numerical execution.

function native_phase_artifact(
    values,
    shape;
    role = "input",
    name = role,
    path = "$role.tensorpack",
)
    payload = write_tensor_pack((
        TensorRecord(;
            name,
            dtype = Kamerton.FP32,
            shape = shape,
            payload = optimizer_test_payload(values),
        ),
    ))
    return RunnerArtifactPayload(
        RunnerOutputDeclaration(
            role,
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            path,
        ),
        payload,
    )
end

function native_phase_fixture(; variant = :adamw32, wide = false, bf16 = false)
    record =
        wide ?
        optimizer_test_record(
            optimizer_variant = variant,
            input_width = 64,
            model_width = 64,
            intermediate_width = 64,
        ) : optimizer_test_record(optimizer_variant = variant)
    if bf16
        execution = record.execution_configuration
        fields = (;
            (
                name => getfield(execution, name) for name in fieldnames(typeof(execution))
            )...
        )
        record = configuration_identity_replace(
            record;
            execution = ExecutionConfiguration(;
                merge(fields, (compute_dtype = :bf16, storage_dtype = :bf16))...,
            ),
        )
    end
    model = record.model_configuration
    parameters = initialize_parameters(model, test_initialization_input(0))
    initialization = optimizer_test_initialization(record)
    state = OptimizerStateAndLedger(
        create_state(record.optimizer_configuration, model, parameters),
        NeuronResetGenerationLedger(initialization.sha256),
    )
    input = native_phase_artifact(
        fill(0.25f0, Int(model.input_width)),
        (UInt64(1), model.input_width),
    )
    target =
        native_phase_artifact(Float32[0.1, -0.2], (UInt64(1), UInt64(2)); role = "target")
    return record, parameters, state, initialization, input, target
end

native_phase_parameter_bytes(parameters) =
    Tuple(entry.value_storage for entry in parameters)

native_phase_moment_bytes(state) = Tuple(
    (
        optimizer_test_moment_bytes(entry.first_moment),
        optimizer_test_moment_bytes(entry.second_moment),
    ) for entry in state.parameter_states
)

function native_phase_dump(record, result)
    parameters = dump_state(
        InitializedEngine(
            record.model_configuration,
            result.parameter_registry,
            nothing,
            nothing,
            Val(:owned),
        ),
    )
    state = dump_state(
        OptimizerStateBindings(record, result.parameter_registry),
        result.state_and_ledger,
    )
    return parameters, state
end
