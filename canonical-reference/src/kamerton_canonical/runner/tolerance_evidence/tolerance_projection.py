"""Pure determined-law projection of joined stores; never control or admission evidence."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ...data_type import Float64Tensor, immutable_float64_tensor
from ...diagnostics.gradient_row_evidence import _BELOW_HEAD_WEIGHT
from ...diagnostics.gradient_row_tolerance import GradientRowAllowance
from ...diagnostics.norm2 import scaled_rms_norm
from ...diagnostics.tolerance_calibration_records import (
    CalibratedRoleIdentity,
    calibrated_record_values,
)
from ...diagnostics.tolerance_numeric import derive_gradient_row_allowances
from ...errors import CanonicalReferenceError
from ...kernels.tolerance_arithmetic import TOLERANCE_PROFILES, ToleranceProfile
from ...tensorpack import TensorDType, TensorRecord, encode_tensorpack
from .tolerance_collection_records import CollectedTolerancePhase
from .tolerance_variants import ProposedTensorAllowance, proposed_tensor_allowance

type ProjectionIdentity = CalibratedRoleIdentity
type ExactKind = Literal["zero", "cohort"] | None
_BASELINE_RELATIVE_LIMIT = 1.0e-7
_FAMILIES = frozenset({"graph", "masters", "moments", "cohort"})
_MATRIX_RANK = 2
_IDENTITY_PART_COUNT = 6


@dataclass(frozen=True, slots=True)
class JoinedProjectionRole:
    """Actual raw stores joined externally to one declared current case/phase/family/name."""

    identity: ProjectionIdentity
    canonical: TensorRecord
    center: TensorRecord
    crosscheck: TensorRecord
    profiles: tuple[tuple[ToleranceProfile, TensorRecord], ...]


@dataclass(frozen=True, slots=True)
class BaselineDistance:
    center_rms: float
    difference_rms: float
    criterion_limit: float
    within_specified_criterion: bool


@dataclass(frozen=True, slots=True)
class ProjectedNumericRole:
    """Reference-derived numbers only; missing control, asset, and admission data stays absent."""

    identity: ProjectionIdentity
    records: tuple[tuple[str, TensorRecord], ...]
    allowance: ProposedTensorAllowance | None
    baseline_distance: BaselineDistance
    exact_kind: ExactKind
    exact_profile_stores_equal: bool | None
    row_bounds: tuple[GradientRowAllowance, ...]
    bf16_variant_mismatch_counts: tuple[int, ...] | None


def _identity(identity: ProjectionIdentity) -> None:
    if not all(identity) or identity[2] not in ("fp32", "bf16") or identity[4] not in _FAMILIES:
        raise CanonicalReferenceError("numeric projection phase/family/name identity differs")


def _collected_record(
    identity: ProjectionIdentity, phases: tuple[CollectedTolerancePhase, ...], profile: str
) -> TensorRecord:
    selected = [
        phase for phase in phases if phase.profile == profile and phase.phase_id == identity[3]
    ]
    if len(selected) != 1:
        raise CanonicalReferenceError("projection requires exactly one profile per declared phase")
    families = [records for family, records in selected[0].families if family == identity[4]]
    if len(families) != 1:
        raise CanonicalReferenceError("projection collected family is missing or duplicated")
    records = [record for record in families[0] if record.name == identity[5]]
    if len(records) != 1:
        raise CanonicalReferenceError("projection collected stored name is missing or duplicated")
    return records[0]


def join_collected_role(
    identity: ProjectionIdentity,
    canonical: TensorRecord,
    center: TensorRecord,
    phases: tuple[CollectedTolerancePhase, ...],
) -> JoinedProjectionRole:
    """Use the saved collector DTO; no generation, stored-table lookup or name normalization."""
    _identity(identity)
    selected = tuple(phase.profile for phase in phases if phase.phase_id == identity[3])
    if len(selected) != len(set(selected)) or set(selected) != {*TOLERANCE_PROFILES, "H2"}:
        raise CanonicalReferenceError("projection collected phase profile coverage differs")
    return JoinedProjectionRole(
        identity,
        canonical,
        center,
        _collected_record(identity, phases, "H2"),
        tuple(
            (profile, _collected_record(identity, phases, profile))
            for profile in TOLERANCE_PROFILES
        ),
    )


def _stores(role: JoinedProjectionRole) -> tuple[tuple[str, TensorRecord], ...]:
    _identity(role.identity)
    if tuple(label for label, _ in role.profiles) != TOLERANCE_PROFILES:
        raise CanonicalReferenceError(
            "numeric projection requires the exact ordered A/P/F/T stores"
        )
    if role.identity[4] == "cohort" and role.center.dtype is not TensorDType.FP32:
        raise CanonicalReferenceError("projection cohort products require FP32 stores")
    records = (("C", role.canonical), ("H1", role.center), ("H2", role.crosscheck), *role.profiles)
    for _, record in records:
        encode_tensorpack((record,))
        if (
            record.name != role.identity[5]
            or record.shape != role.center.shape
            or record.dtype is not role.center.dtype
        ):
            raise CanonicalReferenceError("numeric projection stored name/shape/dtype join differs")
    return records


def _values(records: tuple[tuple[str, TensorRecord], ...]) -> dict[str, Float64Tensor]:
    values = {label: calibrated_record_values(record)[0] for label, record in records}
    for label, value in values.items():
        scaled_rms_norm(value, "projection finite " + label)
    return values


def _baseline_distance(values: Mapping[str, Float64Tensor]) -> BaselineDistance:
    reference = scaled_rms_norm(values["H1"], "projection H1")
    difference = scaled_rms_norm(
        immutable_float64_tensor(values["H2"] - values["H1"]), "projection H2 minus H1"
    )
    limit = _BASELINE_RELATIVE_LIMIT * reference
    return BaselineDistance(reference, difference, limit, difference <= limit)


def _row_bounds(
    role: JoinedProjectionRole, values: Mapping[str, Float64Tensor]
) -> tuple[GradientRowAllowance, ...]:
    if role.identity[4] != "graph" or _BELOW_HEAD_WEIGHT.fullmatch(role.identity[5]) is None:
        return ()
    if role.center.dtype is not TensorDType.FP32 or len(role.center.shape) != _MATRIX_RANK:
        raise CanonicalReferenceError("below-head projection requires its FP32 gradient matrix")
    return derive_gradient_row_allowances(
        values["H1"], tuple(values[profile] for profile in TOLERANCE_PROFILES)
    )


def _mismatch_counts(role: JoinedProjectionRole) -> tuple[int, ...] | None:
    if role.center.dtype is not TensorDType.BF16:
        return None
    center = np.frombuffer(role.center.payload, dtype="<u2")
    return tuple(
        int(np.count_nonzero(np.frombuffer(record.payload, dtype="<u2") != center))
        for _, record in role.profiles
    )


def project_numeric_role(role: JoinedProjectionRole) -> ProjectedNumericRole:
    """Derive only determined data; no candidate/control output sets a limit or earns admission."""
    records = _stores(role)
    values = _values(records)
    cohort = role.identity[4] == "cohort"
    exact: ExactKind = "cohort" if cohort else ("zero" if bool((values["C"] == 0).all()) else None)
    variants = {profile: values[profile] for profile in TOLERANCE_PROFILES}
    storage: Literal["fp32", "bf16"] = "bf16" if role.center.dtype is TensorDType.BF16 else "fp32"
    allowance = None if cohort else proposed_tensor_allowance(values["H1"], variants, storage)
    equal = all(record.payload == role.center.payload for _, record in records) if cohort else None
    return ProjectedNumericRole(
        role.identity,
        records,
        allowance,
        _baseline_distance(values),
        exact,
        equal,
        _row_bounds(role, values),
        _mismatch_counts(role),
    )


def project_numeric_roles(
    declared_roles: tuple[ProjectionIdentity, ...], inputs: tuple[JoinedProjectionRole, ...]
) -> tuple[ProjectedNumericRole, ...]:
    """Preserve declared order and exact coverage without a hard-coded role denominator."""
    if not declared_roles or len(set(declared_roles)) != len(declared_roles):
        raise CanonicalReferenceError("projection declared roles are empty or duplicated")
    for identity in declared_roles:
        _identity(identity)
    by_identity = {role.identity: role for role in inputs}
    if len(by_identity) != len(inputs) or set(by_identity) != set(declared_roles):
        raise CanonicalReferenceError("projection input coverage differs from declared roles")
    return tuple(project_numeric_role(by_identity[identity]) for identity in declared_roles)
