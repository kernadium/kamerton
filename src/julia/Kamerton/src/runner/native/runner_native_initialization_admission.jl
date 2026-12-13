"""Admit published initial bytes once, without replaying parameter initialization."""
function _native_require_fresh_training_authority(
    configuration::ConfigurationRecord,
    parameters::ParameterRegistry,
    initialization::InitializationRecord,
    ledger::NeuronResetGenerationLedger,
)
    _require_initialization_record(configuration.model_configuration, initialization)
    optimizer = configuration.optimizer_configuration
    optimizer isa OptimizerConfiguration || throw(
        OptimizerError(
            :missing_optimizer_configuration,
            "resident training requires an optimizer",
        ),
    )
    isempty(ledger.entries) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "fresh resident training cannot substitute for checkpoint continuation",
        ),
    )
    _native_apply_lineage(
        configuration,
        initialization,
        ledger,
        optimizer.optimizer_variant,
        nothing,
    )
    _validate_parameter_registry(configuration.model_configuration, parameters)
    fingerprint = _parameter_generation_id(parameters.entries).value
    parameters.parameter_generation_id.value ==
    initialization.parameter_generation_id ==
    fingerprint || throw(
        OptimizerError(
            :invalid_phase_authority,
            "fresh parameters differ from initialization generation",
        ),
    )
    parameter_bytes = write_tensor_pack(_engine_state_records(parameters))
    state = create_state(optimizer, configuration.model_configuration, parameters)
    state_bytes = write_tensor_pack(
        _optimizer_state_records(state, configuration.model_configuration),
    )
    for (bytes, reference) in (
        (parameter_bytes, initialization.parameter_tensorpack),
        (state_bytes, initialization.initial_state_tensorpack_or_null),
    )
        length(bytes) == reference.byte_count &&
        hash_tensor_pack(bytes) == reference.sha256 || throw(
            OptimizerError(
                :invalid_phase_authority,
                "fresh training bytes differ from initialization record",
            ),
        )
    end
    return nothing
end
