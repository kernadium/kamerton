"""
Ordinary `apply-optimizer` on the educational host route (PROTOCOL-001; NAMESPACE-001).
One optimizer update of the authenticated complete state from producer-bound gradients: the gradient
snapshot and the successful report of the backward or train-step that produced it. No forward or
backward runs and no gradient is substituted. The snapshot's generation is joined to the descriptor
before numerical work; a graph-only capture (generation equal to fingerprint) is accepted only for
the initial training state. A state after a reset carries its `last_reset_event`, which binds the
current ledger and lineage. The four next-state artifacts publish create-once, report last, with the
required update evidence.
"""

# Contract: PROTOCOL-001 phase_payload_bindings.apply-optimizer roles and their artifact types.
const _RUNNER_APPLY_INPUTS = (
    "parameters" => _RUNNER_TENSORPACK_IDENTITY,
    "optimizer_state" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "optimizer_state_tensorpack" => _RUNNER_TENSORPACK_IDENTITY,
    "neuron_reset_ledger" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
    "gradient_snapshot" => _RUNNER_TENSORPACK_IDENTITY,
    "gradient_snapshot_report" => (_RUNNER_PROTOCOL_CONTRACT_ID, "application/json"),
    "freeze_selection" => (_RUNNER_PROTOCOL_CONTRACT_ID, "application/json"),
)
const _RUNNER_APPLY_OPTIONAL_INPUTS = ("last_reset_event",)
const _RUNNER_APPLY_OUTPUTS = (
    "next_parameters" => _RUNNER_TENSORPACK_IDENTITY,
    "next_optimizer_state" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "next_optimizer_state_tensorpack" => _RUNNER_TENSORPACK_IDENTITY,
    "next_neuron_reset_ledger" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
)
# Contract: PROTOCOL-001 snapshot_identity.snapshot_identity.allowed producers of gradient_snapshot_v1 that this
# route can consume, including the now-authorized isolated cache backward producer.
const _RUNNER_GRADIENT_PRODUCERS = ("backward", "backward-from-cache", "train-step")

function _runner_apply_configuration(request::RunnerRequest)
    request.verb == "apply-optimizer" ||
        _runner_forward_not_implemented("only ordinary apply-optimizer is routed here")
    return _runner_graph_configuration(request)
end

function _runner_admit_apply_optimizer(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
)
    configuration.optimizer_configuration isa OptimizerConfiguration ||
        throw(ConfigurationError("apply-optimizer requires a training configuration"))
    # NAMESPACE-001: the originating workload is required, read only for lineage and equality.
    workload = configuration.workload_configuration
    workload isa WorkloadConfiguration && workload.loss_identity !== nothing || throw(
        ConfigurationError(
            "apply-optimizer requires the originating nonnull workload and loss",
        ),
    )
    _runner_require_verb_input_roles(
        request,
        _RUNNER_APPLY_INPUTS,
        _RUNNER_APPLY_OPTIONAL_INPUTS,
        "apply-optimizer",
    )
    _runner_require_verb_output_roles(request, _RUNNER_APPLY_OUTPUTS, "apply-optimizer")
    _runner_admit_apply_execution(executor, configuration.execution_configuration)
    return configuration
end
