"""Authentication of captured completed-reset snapshots and deterministic replay material."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    ParameterShapePlan,
)
from kamerton_python_shared.configuration.metadata import ModelDimensions, ParameterDescriptor
from kamerton_python_shared.diagnostics._reset_snapshot import (
    ResetSnapshotValidation,
    require_parameter_snapshot,
)

from .errors import CompletedResetValidationRule, DiagnosticError, completed_reset_failure
from .reset_primitives import (
    expected_cohort_count,
    expected_representation,
    is_lower_sha256,
    require_binary32_payload,
    require_byte_payload,
    require_canonical_payload_digest,
    require_closed_unit_products,
    require_finite_binary32,
    require_ledger_entry_domain,
)
from .reset_records import (
    COMPLETED_RESET_SNAPSHOT_SCHEMA_ID,
    CompletedResetBinary32Payload,
    CompletedResetBytePayload,
    CompletedResetCohortSnapshot,
    CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot,
    CompletedResetLedgerSnapshot,
    CompletedResetMaterialReplayRequest,
    CompletedResetMaterialSlice,
    CompletedResetMomentSnapshot,
    CompletedResetParameterSnapshot,
    CompletedResetStateSnapshot,
    CompletedResetValidationContext,
)


def _require_finite(bits: tuple[int, ...], *, nonnegative: bool, role: str) -> None:
    require_finite_binary32(bits, nonnegative=nonnegative, role=role)


class _FinitePayloadCheck(Protocol):
    def __call__(self, bits: tuple[int, ...], *, nonnegative: bool, role: str) -> None: ...


def reset_snapshot_validation(
    authenticate_binary32: Callable[
        [CompletedResetBinary32Payload, int, str, CompletedResetValidationRule], None
    ],
    require_finite: _FinitePayloadCheck,
) -> ResetSnapshotValidation:
    """Bind existing payload policy without taking native snapshot/admission ownership."""

    def check_binary32(value: object, count: int, role: str, rule: str) -> None:
        authenticate_binary32(
            cast(CompletedResetBinary32Payload, value),
            count,
            role,
            CompletedResetValidationRule(rule),
        )

    return ResetSnapshotValidation(
        CompletedResetParameterSnapshot,
        CompletedResetMomentSnapshot,
        check_binary32,
        _snapshot_bytes,
        require_finite,
        expected_representation,
        _snapshot_failure,
    )


def _snapshot_bytes(value: object, count: int, role: str, rule: str) -> None:
    require_byte_payload(
        cast(CompletedResetBytePayload, value), count, role, CompletedResetValidationRule(rule)
    )


def _snapshot_failure(rule: str, message: str) -> DiagnosticError:
    return completed_reset_failure(CompletedResetValidationRule(rule), message)


_SNAPSHOT_VALIDATION = reset_snapshot_validation(require_binary32_payload, _require_finite)


def _require_ledger(
    snapshot: CompletedResetLedgerSnapshot,
    configuration: ModelConfiguration,
    role: str,
) -> None:
    require_snapshot_ledger(snapshot, configuration, role)


def require_snapshot_ledger(
    snapshot: CompletedResetLedgerSnapshot,
    configuration: ModelDimensions,
    role: str,
) -> None:
    """Authenticate captured ledger bytes, lineage identity, and ordered entries."""

    if type(snapshot) is not CompletedResetLedgerSnapshot or type(snapshot.entries) is not tuple:
        raise completed_reset_failure(
            CompletedResetValidationRule.LEDGER_DOMAIN,
            f"the {role} reset ledger structure is invalid",
        )
    require_canonical_payload_digest(
        snapshot.canonical_payload,
        snapshot.payload_sha256,
        f"{role} reset ledger",
        CompletedResetValidationRule.SNAPSHOT_PAYLOAD,
    )
    if not is_lower_sha256(snapshot.initialization_identity_sha256):
        raise completed_reset_failure(
            CompletedResetValidationRule.LEDGER_DOMAIN,
            f"the {role} reset ledger lineage identity is invalid",
        )
    require_ledger_entry_domain(snapshot.entries, configuration, role)


def _require_cohorts(
    snapshot: CompletedResetStateSnapshot,
    configuration: ModelConfiguration,
    role: str,
) -> None:
    cohorts = snapshot.cohorts
    if type(cohorts) is not CompletedResetCohortSnapshot:
        raise completed_reset_failure(
            CompletedResetValidationRule.COHORT_INVENTORY,
            f"the {role} cohort snapshot structure is invalid",
        )
    count = expected_cohort_count(configuration)
    require_snapshot_cohort_payloads(
        snapshot,
        count,
        role,
        SnapshotCohortChecks(
            require_binary32_payload,
            require_closed_unit_products,
            lambda ledger: _require_ledger(ledger, configuration, role),
        ),
    )


@dataclass(frozen=True, slots=True)
class SnapshotCohortChecks:
    """Carrier decoding and ledger admission for the captured-cohort custody flow."""

    binary32: Callable[
        [CompletedResetBinary32Payload, int, str, CompletedResetValidationRule], None
    ]
    products: Callable[[tuple[tuple[int, ...], tuple[int, ...]], str], None]
    ledger: Callable[[CompletedResetLedgerSnapshot], None]


def require_snapshot_cohort_payloads(
    snapshot: CompletedResetStateSnapshot, count: int, role: str, checks: SnapshotCohortChecks
) -> None:
    """Require both beta-product byte images before ledger and optional retained-event custody."""

    cohorts = snapshot.cohorts
    checks.binary32(
        cohorts.first_beta_product,
        count,
        f"{role} first-beta cohort",
        CompletedResetValidationRule.SNAPSHOT_PAYLOAD,
    )
    checks.binary32(
        cohorts.second_beta_product,
        count,
        f"{role} second-beta cohort",
        CompletedResetValidationRule.SNAPSHOT_PAYLOAD,
    )
    if type(cohorts.update_count) is not int or cohorts.update_count < 0:
        raise completed_reset_failure(
            CompletedResetValidationRule.COHORT_INVENTORY,
            f"the {role} update count must be a nonnegative integer",
        )
    checks.products((cohorts.first_beta_product.bits, cohorts.second_beta_product.bits), role)
    checks.ledger(snapshot.ledger)
    event = snapshot.last_reset_event
    if event is not None:
        if type(event) is not CompletedResetEventSnapshot:
            raise completed_reset_failure(
                CompletedResetValidationRule.SNAPSHOT_AUTHORITY,
                f"the {role} reset event structure is invalid",
            )
        require_canonical_payload_digest(
            event.canonical_payload,
            event.payload_sha256,
            f"{role} reset event",
            CompletedResetValidationRule.SNAPSHOT_PAYLOAD,
        )


@dataclass(frozen=True, slots=True)
class SnapshotInventoryBinding[Descriptor: ParameterDescriptor]:
    """Admitted native plan/variant and captured-value validator; no state authority."""

    configuration_sha256: str
    optimizer_variant: str
    plan: Sequence[Descriptor]
    validation: ResetSnapshotValidation


def require_captured_snapshot_inventory[Descriptor: ParameterDescriptor](
    binding: SnapshotInventoryBinding[Descriptor],
    snapshot: CompletedResetStateSnapshot,
    role: str,
    authenticate_cohorts: Callable[[], None],
) -> None:
    """Authenticate snapshot authority, parameter inventory, and cohorts."""

    if (
        type(snapshot) is not CompletedResetStateSnapshot
        or snapshot.schema_id != COMPLETED_RESET_SNAPSHOT_SCHEMA_ID
        or snapshot.configuration_sha256 != binding.configuration_sha256
        or snapshot.optimizer_variant_id != binding.optimizer_variant
        or not is_lower_sha256(snapshot.parameter_generation_id)
        or type(snapshot.parameters) is not tuple
        or len(snapshot.parameters) != len(binding.plan)
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.SNAPSHOT_AUTHORITY,
            f"the {role} snapshot authority or parameter inventory is inconsistent",
        )
    for descriptor, parameter in zip(binding.plan, snapshot.parameters, strict=True):
        require_parameter_snapshot(
            parameter, descriptor, binding.optimizer_variant, role, binding.validation
        )
    authenticate_cohorts()


def require_snapshot_inventory(
    configuration: ConfigurationRecord,
    configuration_sha256: str,
    plan: ParameterShapePlan,
    snapshot: CompletedResetStateSnapshot,
    role: str,
) -> None:
    """Authenticate complete inventory, payload, representation, and finite domains."""

    optimizer = configuration.optimizer_configuration
    if optimizer is None:
        raise completed_reset_failure(
            CompletedResetValidationRule.INPUT_AUTHENTICATION,
            "completed-reset validation requires an optimizer configuration",
        )
    require_captured_snapshot_inventory(
        SnapshotInventoryBinding(
            configuration_sha256, optimizer.optimizer_variant, plan, _SNAPSHOT_VALIDATION
        ),
        snapshot,
        role,
        lambda: _require_cohorts(snapshot, configuration.model_configuration, role),
    )


def authenticate_material(
    context: CompletedResetValidationContext,
) -> tuple[CompletedResetMaterialSlice, ...]:
    """Replay and authenticate every deterministic reset slice before comparison."""

    request = CompletedResetMaterialReplayRequest(
        context.configuration_sha256,
        context.before.parameter_generation_id,
        context.reset_event.parameter_seed,
        context.reset_event.initialization_identity_sha256,
        context.reset_event.selected_slices,
    )
    try:
        replayed = context.material_replay.replay(request)
    except DiagnosticError:
        raise
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.MATERIAL_REPLAY,
            "reset-material replay failed before publishing complete evidence",
        ) from error
    return authenticate_replayed_material(
        replayed,
        context.reset_event.selected_slices,
        context.configuration.model_configuration.model_width,
        require_binary32_payload,
    )


def authenticate_replayed_material(
    replayed: tuple[CompletedResetMaterialSlice, ...],
    selections: tuple[CompletedResetEventSliceSnapshot, ...],
    expected_count: int,
    authenticate_binary32: Callable[
        [CompletedResetBinary32Payload, int, str, CompletedResetValidationRule], None
    ],
) -> tuple[CompletedResetMaterialSlice, ...]:
    """Authenticate replayed slice payloads against model width and event digests."""

    if type(replayed) is not tuple or len(replayed) != len(selections):
        raise completed_reset_failure(
            CompletedResetValidationRule.MATERIAL_REPLAY,
            "reset-material replay returned the wrong slice inventory",
        )
    for expected, actual in zip(selections, replayed, strict=True):
        if type(actual) is not CompletedResetMaterialSlice or actual.selection != expected:
            raise completed_reset_failure(
                CompletedResetValidationRule.MATERIAL_REPLAY,
                "reset-material replay does not bind the completed event selection",
            )
        payloads = (
            (
                "up-projection row",
                actual.up_projection_row,
                actual.up_projection_event_sha256,
                expected.up_projection_row_sha256,
            ),
            (
                "gate-projection row",
                actual.gate_projection_row,
                actual.gate_projection_event_sha256,
                expected.gate_projection_row_sha256,
            ),
            (
                "down-projection column",
                actual.down_projection_column,
                actual.down_projection_event_sha256,
                expected.down_projection_column_sha256,
            ),
        )
        for role, payload, replay_identity, event_identity in payloads:
            authenticate_binary32(
                payload,
                expected_count,
                f"replayed {role}",
                CompletedResetValidationRule.MATERIAL_REPLAY,
            )
            if replay_identity != event_identity or payload.sha256 != event_identity:
                raise completed_reset_failure(
                    CompletedResetValidationRule.MATERIAL_REPLAY,
                    f"replayed {role} does not bind the completed event digest",
                )
    return replayed
