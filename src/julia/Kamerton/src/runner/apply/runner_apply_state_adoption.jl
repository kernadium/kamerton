"""
Authenticate the complete incoming state against the adopted generation and its lineage. A graph-only
capture carries the byte-fingerprint generation, which only the initial training state may adopt
(PROTOCOL-001 graph_consumers: such gradients cannot be adopted into a later training generation).
"""
function _runner_apply_state(
    configuration::ConfigurationRecord,
    artifacts::Dict,
    parameters::ParameterRegistry,
)
    model = configuration.model_configuration
    initialization, descriptor_bytes, descriptor =
        _runner_decode_optimizer_bindings(artifacts)
    # Joins the snapshot's generation (the parameters' authority) to the descriptor's.
    state = _runner_load_optimizer_state(
        configuration,
        parameters,
        artifacts,
        descriptor_bytes,
        descriptor,
    )
    state.neuron_reset_generation_ledger.initialization_event_identity_sha256 ==
    initialization.sha256 || throw(
        OptimizerError(
            :invalid_phase_authority,
            "ledger and initialization lineage differ",
        ),
    )
    if parameters.parameter_generation_id.value ==
       _parameter_generation_id(parameters.entries).value
        _runner_initial_training_state(
            initialization,
            state,
            artifacts["parameters"].reference,
            artifacts["optimizer_state_tensorpack"].reference,
        ) || throw(
            RunnerError(
                :invalid_request,
                "a graph-only gradient capture cannot be adopted into a later training generation",
            ),
        )
        _native_require_fresh_training_authority(
            configuration,
            parameters,
            initialization,
            state.neuron_reset_generation_ledger,
        )
    end
    return (;
        initialization,
        descriptor,
        state,
        history = _runner_last_reset_event(artifacts),
        freeze = _runner_freeze_selection(model, artifacts["freeze_selection"]),
    )
end
