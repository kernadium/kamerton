"""
Compose the consumer-owned apply request from the admitted gradients, their original graph sources
(the input and target contents before execution rounding) and the state lineage.
"""
function _native_optimizer_request end

function _native_optimizer_request(
    configuration::ConfigurationRecord,
    parameters::ParameterRegistry,
    gradients::GradientRegistry,
    gradient_sha256::String,
    input_sha256::String,
    target_sha256::String,
    state::OptimizerStateAndLedger,
    initialization::InitializationRecord,
    freeze::OptimizerFreezeSelection;
    last_reset_event = nothing,
)
    optimizer = configuration.optimizer_configuration
    optimizer isa OptimizerConfiguration || throw(
        OptimizerError(
            :missing_optimizer_configuration,
            "native apply requires the original optimizer configuration",
        ),
    )
    ledger_sha, event_sha = _native_apply_lineage(
        configuration,
        initialization,
        state.neuron_reset_generation_ledger,
        state.optimizer_state.optimizer_variant,
        last_reset_event,
    )
    bindings = OptimizerStateBindings(configuration, parameters)
    # This authenticates compatibility/provenance as well as the complete current
    # state and ledger, independently of their historical producer configuration.
    dump = dump_state(bindings, state)
    sources = _OptimizerPhaseSources(
        configuration,
        input_sha256,
        target_sha256,
        initialization.sha256,
        ledger_sha,
        event_sha,
    )
    context = _OptimizerPhaseContext(
        sources,
        parameters.parameter_generation_id.value,
        _parameter_generation_id(parameters.entries).value,
        dump.artifact.state_tensorpack.sha256,
        gradient_sha256,
    )
    return OptimizerStepRequest(
        parameters,
        gradients,
        state.optimizer_state,
        freeze,
        context,
    )
end
