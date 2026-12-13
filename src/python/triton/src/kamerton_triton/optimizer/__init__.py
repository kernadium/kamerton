"""python_triton device-resident optimizer state and backend-free operation port.

The neuron reset composition in ``.reset`` is imported from its own module only. Its reset
request, material authentication and decoding, ledger advance and generation are Triton-owned; it
consumes only designated canonical contract records and codecs.
"""

from .errors import OptimizerStateError, OptimizerStateErrorCode
from .freeze import ALL_COHORTS_ACTIVE, FreezeSelection
from .persistence import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateDump,
    capture_state_tensorpack,
    dump_state,
    load_state,
)
from .state import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerMomentState,
    OptimizerParameterMomentState,
    OptimizerState,
    OptimizerStateTensor,
    UpdateCohortAgeState,
)
from .state_factory import create_state
from .step import OptimizerStepRequest, OptimizerStepResult, apply_step
from .step_validation import validate_update_state

__all__ = [
    "ALL_COHORTS_ACTIVE",
    "Binary32MomentState",
    "BlockwiseQ8MomentState",
    "FreezeSelection",
    "OptimizerMomentState",
    "OptimizerParameterMomentState",
    "OptimizerState",
    "OptimizerStateAndLedger",
    "OptimizerStateArtifactPayloads",
    "OptimizerStateDump",
    "OptimizerStateError",
    "OptimizerStateErrorCode",
    "OptimizerStateTensor",
    "OptimizerStepRequest",
    "OptimizerStepResult",
    "UpdateCohortAgeState",
    "apply_step",
    "capture_state_tensorpack",
    "create_state",
    "dump_state",
    "load_state",
    "validate_update_state",
]
