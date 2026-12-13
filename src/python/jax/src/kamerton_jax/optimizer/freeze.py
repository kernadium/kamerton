"""Owned request-local whole-cohort admission over the designated freeze-selection codec."""

from dataclasses import dataclass

from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.runner.protocol.protocol_records import encode_freeze_selection_json
from kamerton_python_shared.optimizer.program.input_signatures import (
    decode_frozen_cohort_ordinals,
)
from kamerton_python_shared.optimizer.program.input_signatures import (
    require_cohort_activity as require_activity_bits,
)
from kamerton_python_shared.optimizer.state.custody import CohortActivity

from kamerton_jax.configuration import ConfigurationRecord

from .errors import OptimizerDeviceOperationError, OptimizerStateError, OptimizerStateErrorCode


@dataclass(frozen=True, slots=True)
class AuthenticatedFreezeSelection:
    frozen_cohorts: frozenset[int]
    canonical_bytes: bytes


def authenticate_freeze_selection(
    configuration: ConfigurationRecord, selection: FreezeSelection
) -> AuthenticatedFreezeSelection:
    model = configuration.model_configuration
    try:
        if type(selection) is not FreezeSelection:
            raise ValueError("freeze selection must use its exact shared representation")
        frozen = decode_frozen_cohort_ordinals(selection.update_cohort_ordinals, model)
        return AuthenticatedFreezeSelection(frozen, encode_freeze_selection_json(model, selection))
    except (AttributeError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_FREEZE_SELECTION, str(error)
        ) from error


# The private all-active JAX program fixtures' default; the adapter reads it as all active.
EMPTY_COHORT_ACTIVITY = CohortActivity(b"")


def require_cohort_activity(activity: CohortActivity, count: int) -> None:
    """Empty activity is allowed solely by existing private all-active JAX program fixtures."""

    require_activity_bits(
        activity,
        (0, count),
        refusal=OptimizerDeviceOperationError,
        message="cohort activity requires one exact bit per cohort",
    )


__all__ = ["ALL_COHORTS_ACTIVE", "FreezeSelection"]
