"""Optimizer continuity captured from admitted state before checkpoint loading.

The optimizer, training-step, train and reset preparations share this one
capture. Each caller names its own refusal identifiers, so their reported
failures stay consistent across verbs.
"""

from kamerton_mojo.configuration import AuthenticatedInitializationInput
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvidence,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.reset.reset_event_admission import admit_reset_event
from kamerton_mojo.runner.tensor_artifacts import _payload
from kamerton_mojo.runner.train.training_state_admission import (
    AuthenticatedTrainingState,
)
from kamerton_mojo.runner.types import EngineRequest


struct _OptimizerContinuity(Movable):
    var continuity: _OptimizerDeviceContinuity
    var source_configuration: String

    def __init__(
        out self,
        var continuity: _OptimizerDeviceContinuity,
        source_configuration: String,
    ):
        self.continuity = continuity^
        self.source_configuration = source_configuration

    def into_continuity(deinit self) -> _OptimizerDeviceContinuity:
        return self.continuity^


def capture_optimizer_continuity(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    state: AuthenticatedTrainingState,
    initialization: AuthenticatedInitializationInput,
    evidence_refusal: String,
    continuity_refusal: String,
) raises OperationFailure -> _OptimizerContinuity:
    """Bind the last reset event, when declared, and the retained ledger."""
    var evidence = Optional[OptimizerResetEvidence]()
    for reference in request.inputs():
        if reference.name() == "last_reset_event":
            var payload = _payload(inputs, "last_reset_event")
            var event = admit_reset_event(payload)
            var ledger = _payload(inputs, "neuron_reset_ledger")
            try:
                evidence = Optional(
                    OptimizerResetEvidence(
                        state.optimizer._neuron_reset_generation_ledger.copy(),
                        ledger.bytes(),
                        ledger.reference().sha256(),
                        event^,
                        payload.bytes(),
                        payload.reference().sha256(),
                    )
                )
            except _:
                raise _io(evidence_refusal)
    var continuity: _OptimizerDeviceContinuity
    var source_configuration: String
    try:
        source_configuration = state.optimizer.source_configuration_sha256()
        continuity = _OptimizerDeviceContinuity(
            state.configuration_sha256,
            state.initialization.sha256(),
            initialization.parameter_seed(),
            state.optimizer.parameter_generation_id(),
            state.optimizer._neuron_reset_generation_ledger.copy(),
            evidence^,
        )
    except _:
        raise _io(continuity_refusal)
    return _OptimizerContinuity(continuity^, source_configuration)
