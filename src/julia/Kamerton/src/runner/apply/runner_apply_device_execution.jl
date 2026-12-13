"""Validate imported-gradient semantics before allocating any resident state."""
function _runner_device_apply_sources(configuration, sources)
    parameters, admitted = sources.parameters, sources.admitted
    snapshot = _snapshot_gradients(
        configuration.model_configuration,
        parameters,
        sources.gradients,
    )
    native = _native_optimizer_request(
        configuration,
        parameters,
        sources.gradients,
        _optimizer_gradient_sha256(parameters, snapshot),
        sources.input_sha256,
        sources.target_sha256,
        admitted.state,
        admitted.initialization,
        admitted.freeze;
        last_reset_event = admitted.history,
    )
    return (; snapshot, native)
end
