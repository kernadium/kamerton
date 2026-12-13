"""
Ordinary `train-step` on the educational host route (PROTOCOL-001), from an authenticated
initial or producer-bound training state. One target-free forward, one backward and one optimizer update run over
private state; the seven mandatory outputs and the report publish create-once, report last. Later
training state needs `parameter_state_report` (PROTOCOL-001 parameter_generation_authority.state_consumers)
and reset continuation needs `last_reset_event`; all lineage joins precede numerical work.
Diagnostic capture remains unimplemented and is never silently ignored.
"""

# Contract: PROTOCOL-001 phase_payload_bindings.train-step roles and their artifact types.
const _RUNNER_OPTIMIZER_STATE_IDENTITY =
    ("kamerton:optimizer_state:1.0", "application/json")
const _RUNNER_TRAIN_STEP_INPUTS = (
    "parameters" => _RUNNER_TENSORPACK_IDENTITY,
    "input" => _RUNNER_TENSORPACK_IDENTITY,
    "target" => _RUNNER_TENSORPACK_IDENTITY,
    "optimizer_state" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "optimizer_state_tensorpack" => _RUNNER_TENSORPACK_IDENTITY,
    "neuron_reset_ledger" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "freeze_selection" => (_RUNNER_PROTOCOL_CONTRACT_ID, "application/json"),
    "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
)
const _RUNNER_TRAIN_STEP_OPTIONAL_INPUTS =
    ("diagnostic_capture_selection", "last_reset_event", "parameter_state_report")
const _RUNNER_TRAIN_STEP_OUTPUTS = (
    "output" => _RUNNER_TENSORPACK_IDENTITY,
    "backward_output" => _RUNNER_TENSORPACK_IDENTITY,
    "gradient_snapshot" => _RUNNER_TENSORPACK_IDENTITY,
    "next_parameters" => _RUNNER_TENSORPACK_IDENTITY,
    "next_optimizer_state" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "next_optimizer_state_tensorpack" => _RUNNER_TENSORPACK_IDENTITY,
    "next_neuron_reset_ledger" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
)
# Private one-process forward/backward pairing; it never leaves this invocation.
const _RUNNER_TRAIN_STEP_BATCH_IDENTITY = "ordinary_train_step"
# Contract: OPT-STATE-001 transaction_and_refusal.exit_mapping for optimizer failures.
const _RUNNER_TRAIN_STEP_NONFINITE =
    (:nonfinite_gradient, :nonfinite_state, :nonfinite_update)
const _RUNNER_TRAIN_STEP_PERSISTED = (
    :compatibility_authentication_failed,
    :descriptor_authentication_failed,
    :invalid_descriptor,
    :invalid_persisted_state,
    :payload_authentication_failed,
    :payload_extent_out_of_bounds,
    :state_inventory_mismatch,
    :state_representation_mismatch,
    :invalid_neuron_reset_ledger,
    :state_provenance_mismatch,
)
const _RUNNER_TRAIN_STEP_REQUEST = (
    :configuration_mismatch,
    :optimizer_variant_mismatch,
    :parameter_generation_mismatch,
    :invalid_freeze_selection,
    :invalid_phase_authority,
    :invalid_reset_selection,
    :invalid_reset_authority,
    :parameter_plan_mismatch,
    :parameter_inventory_mismatch,
    :missing_optimizer_configuration,
)


"""
OPT-STATE-001 exit classes for optimizer-verb failures and PROTOCOL-001 `phase_isolation.failure_classes` for
consumed snapshots; the shared operation mapping covers the rest.
"""
function _runner_optimizer_error_class(error, operation::String)
    if error isa RunnerError
        error.code in (:invalid_input_encoding, :invalid_producer_report) &&
            return (4, "invalid_$(operation)_artifact")
        error.code === :producer_binding_mismatch &&
            return (2, "invalid_$(operation)_value")
    end
    if error isa OptimizerError
        return _runner_optimizer_state_failure_class(error, operation)
    end
    if error isa EngineError
        error.code === :nonfinite_gradient && return (3, "non_finite")
        error.code === :gradient_inventory_mismatch &&
            return (2, "invalid_$(operation)_value")
    end
    error isa Union{CapabilityRefused,ParameterRegistryError,StrictMathFixtureError} &&
        return (1, "$(operation)_execution_failed")
    return _runner_operation_error_class(error, operation)
end

_runner_optimizer_failure(request::RunnerRequest, error, operation::String) =
    _runner_failure_result(request, error, _runner_optimizer_error_class(error, operation))

_runner_train_step_failure(request::RunnerRequest, error) =
    _runner_optimizer_failure(request, error, "train_step")

function _runner_optimizer_state_failure_class(error, operation)
    error.code in _RUNNER_TRAIN_STEP_NONFINITE && return (3, "non_finite")
    error.code in _RUNNER_TRAIN_STEP_PERSISTED &&
        return (4, "invalid_$(operation)_artifact")
    error.code in _RUNNER_TRAIN_STEP_REQUEST && return (2, "invalid_$(operation)_value")
    return (1, "$(operation)_execution_failed")
end
