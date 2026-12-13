"""Authenticate request-local whole-cohort freeze selection before device work."""

from dataclasses import dataclass

from kamerton_canonical.configuration import parse_configuration, validate_configuration
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.runner.protocol.protocol_records import encode_freeze_selection_json
from kamerton_python_shared.optimizer.program.input_signatures import (
    decode_frozen_cohort_ordinals,
)
from kamerton_python_shared.optimizer.program.input_signatures import (
    require_cohort_activity as require_activity_bits,
)
from kamerton_python_shared.optimizer.state.custody import CohortActivity

from kamerton_triton.configuration import AdmittedConfiguration

from .errors import OptimizerDeviceOperationError, OptimizerStateError, OptimizerStateErrorCode


@dataclass(frozen=True, slots=True)
class AuthenticatedFreezeSelection:
    """Own selected ordinals and their exact current protocol leaf authority."""

    frozen_cohorts: frozenset[int]
    canonical_bytes: bytes


def authenticate_freeze_selection(
    configuration: AdmittedConfiguration,
    selection: FreezeSelection,
) -> AuthenticatedFreezeSelection:
    """Reauthenticate the target plan and selection without consulting saved state policy."""

    try:
        if type(selection) is not FreezeSelection:
            raise TypeError("freeze selection must use its exact shared type")
        selection = FreezeSelection(update_cohort_ordinals=selection.update_cohort_ordinals)
        parsed = parse_configuration(
            configuration.serialize(),
            expected_byte_count=configuration.byte_count,
            expected_sha256=configuration.configuration_sha256,
        )
        model = validate_configuration(parsed).model_configuration
        frozen = decode_frozen_cohort_ordinals(selection.update_cohort_ordinals, model)
        return AuthenticatedFreezeSelection(
            frozen,
            encode_freeze_selection_json(model, selection),
        )
    except (AttributeError, CanonicalReferenceError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_FREEZE_SELECTION,
            "optimizer freeze selection must select sorted unique complete target cohorts",
        ) from error


def require_cohort_activity(activity: CohortActivity, count: int) -> None:
    """Triton program transport always carries one explicit bit for every cohort."""

    require_activity_bits(
        activity,
        (count,),
        refusal=OptimizerDeviceOperationError,
        message="cohort activity must contain one exact bit per cohort",
    )


__all__ = ["ALL_COHORTS_ACTIVE", "FreezeSelection"]
