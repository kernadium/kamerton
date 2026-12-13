"""Shared synthetic checkout and tensor-record builders for diagnostics tests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import rfc8785

from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.norm2 import scaled_rms_norm
from kamerton_canonical.diagnostics.tolerance_asset_records import ComparisonToleranceAsset
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedRoleIdentity,
    CalibratedToleranceScope,
    calibrated_record_values,
)
from kamerton_canonical.diagnostics.tolerance_calibration_store import registered_calibration_rows
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.suite.suite_records import encode_case_manifest
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import (
    JoinedProjectionRole,
    ProjectedNumericRole,
    ProjectionIdentity,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_variants import (
    ProposedComparisonBinding,
    compare_proposed_tensor,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True, kw_only=True)
class SyntheticRowSpec:
    """Parameters for building one authenticated compact calibration row in tmp_path."""

    identity: CalibratedRoleIdentity
    comparison_id: str
    owning_asset_sha256: str
    canonical: TensorRecord
    center: TensorRecord
    maximum_rms_error: float
    maximum_store_error: float
    center_tensorpack_index: int | None = None


def fp32_record(name: str, values: np.ndarray[Any, np.dtype[np.float32]]) -> TensorRecord:
    """Encode an FP32 numpy array into a TensorRecord."""
    array = np.asarray(values, dtype="<f4")
    return TensorRecord(
        name=name,
        dtype=TensorDType.FP32,
        shape=tuple(int(extent) for extent in array.shape),
        payload=array.tobytes(),
    )


def bf16_record(name: str, words: tuple[int, ...]) -> TensorRecord:
    """Encode raw BF16 uint16 words into a TensorRecord."""
    array = np.asarray(words, dtype="<u2")
    return TensorRecord(
        name=name,
        dtype=TensorDType.BF16,
        shape=(len(words),),
        payload=array.tobytes(),
    )


def fp64_record(name: str, values: tuple[float, ...]) -> TensorRecord:
    """Encode FP64 scalar values into a pre-round TensorRecord."""
    array = np.asarray(values, dtype="<f8")
    return TensorRecord(
        name=name,
        dtype=TensorDType.FP64,
        shape=(len(values),),
        payload=array.tobytes(),
    )


def synthetic_row(spec: SyntheticRowSpec) -> dict[str, Any]:
    """Build one compact calibration.json row obeying the live TOL-001 schema."""
    center_values, _ = calibrated_record_values(spec.center)
    floor = 1.3e-6 * scaled_rms_norm(center_values, "H1")
    limit = max(1.10 * spec.maximum_rms_error, floor)
    canonical_sha = hashlib.sha256(spec.canonical.payload).hexdigest()
    return {
        "identity": list(spec.identity),
        "comparison_id": spec.comparison_id,
        "owning_asset_sha256": spec.owning_asset_sha256,
        "control_screen_met": True,
        "control_gaps": [],
        "canonical": {
            "name": spec.canonical.name,
            "dtype": "fp32",
            "shape": list(spec.canonical.shape),
            "payload_sha256": canonical_sha,
        },
        "center_tensorpack": spec.center_tensorpack_index,
        "check_type": "rms",
        "limit": limit,
        "maximum_profile_rms_error": spec.maximum_rms_error,
        "maximum_profile_store_error": spec.maximum_store_error,
        "storage_floor": floor,
        "bf16_count": None,
        "disclosure": None,
    }


def write_calibration_checkout(
    root: Path,
    policy: dict[str, Any],
    calibration_document: dict[str, Any],
    packs: dict[str, bytes],
) -> Path:
    """Write canonical policy, calibration registry, and optional center packs into tmp_path."""
    policy_path = root / "spec/decisions/TOL-001.json"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_bytes(rfc8785.dumps(policy))
    registry_path = root / calibration.CALIBRATION_PATH
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_bytes(rfc8785.dumps(calibration_document))
    data_dir = root / "docs/evidence/goldens/tolerance-calibration"
    data_dir.mkdir(parents=True, exist_ok=True)
    for relative, payload in packs.items():
        target = data_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return data_dir.resolve(strict=True)


def synthetic_scope(
    root: Path,
    data_dir: Path,
    roster_phase: tuple[str, Literal["fp32", "bf16"], str],
) -> CalibratedToleranceScope:
    """Construct an authenticated scope for a tmp_path checkout from the current suite manifest."""
    roster_id, numeric_mode, phase_id = roster_phase
    suite = load_current_witness_suite(ROOT)
    case = next(
        item
        for item in suite.cases
        if (item.manifest.roster_id, item.manifest.numeric_mode) == (roster_id, numeric_mode)
    )
    return CalibratedToleranceScope(
        source_root=root,
        calibration_data_directory=data_dir,
        case_id=case.manifest.case_id,
        roster_id=roster_id,
        numeric_mode=numeric_mode,
        phase_id=phase_id,
        case_manifest_sha256=case.manifest_sha256,
        manifest_payload=encode_case_manifest(case.manifest),
    )


def replace_calibration_row(
    identity: CalibratedRoleIdentity,
    replacement: dict[str, Any],
) -> dict[str, Any]:
    """Load live calibration.json and swap or append one synthetic row."""
    document = json.loads((ROOT / calibration.CALIBRATION_PATH).read_bytes())
    target = list(identity)
    replaced = False
    updated_rows: list[dict[str, Any]] = []
    for row in document["rows"]:
        if row["identity"] == target:
            updated_rows.append(replacement)
            replaced = True
        else:
            updated_rows.append(row)
    if not replaced:
        updated_rows.append(replacement)
    document["rows"] = updated_rows
    return dict(document)


def joined_fp32_role(
    identity: ProjectionIdentity,
    center_values: np.ndarray[Any, np.dtype[np.float32]],
    profile_deltas: tuple[float, float, float] | tuple[float, float, float, float],
) -> JoinedProjectionRole:
    """Create a joined FP32 role whose A/P/F/T profiles perturb flat coordinate 0."""
    name = identity[5]
    center = fp32_record(name, center_values)
    profile_labels: tuple[Literal["A", "P", "F", "T"], ...] = ("A", "P", "F", "T")
    deltas = (
        (*profile_deltas, 0.0) if len(profile_deltas) == len(profile_labels) - 1 else profile_deltas
    )
    profiles: list[tuple[Literal["A", "P", "F", "T"], TensorRecord]] = []
    for label, delta in zip(profile_labels, deltas, strict=True):
        shifted = center_values.copy()
        shifted.flat[0] = np.float32(float(shifted.flat[0]) + delta)
        profiles.append((label, fp32_record(name, shifted)))
    return JoinedProjectionRole(
        identity=identity,
        canonical=center,
        center=center,
        crosscheck=center,
        profiles=(profiles[0], profiles[1], profiles[2], profiles[3]),
    )


def assert_apf_pass(
    role: JoinedProjectionRole,
    projected: ProjectedNumericRole,
    owner: ComparisonToleranceAsset | None = None,
    permitted_count: int | None = None,
) -> None:
    """Assert every lawful witness profile (A, P, F) passes the projected comparator."""
    canonical_values, _ = calibrated_record_values(role.canonical)
    center_values, center_codes = calibrated_record_values(role.center)
    assert projected.allowance is not None
    for label, record in role.profiles:
        profile_values, profile_codes = calibrated_record_values(record)
        diagnostic = compare_proposed_tensor(
            canonical_values,
            center_values,
            profile_values,
            projected.allowance,
            ProposedComparisonBinding(
                role.identity[5] if owner is None else owner.comparison_id,
                owner,
                center_codes,
                profile_codes,
                permitted_count,
            ),
        )
        assert diagnostic.passed, (label, diagnostic.failure_reason_ids)


def expected_calibration_dispositions(
    source_root: Path,
    *,
    include: Callable[[CalibratedRoleIdentity], bool] | None = None,
) -> Mapping[CalibratedRoleIdentity, Literal["checked", "no_evidence"]]:
    """Return expected checked or no_evidence dispositions directly from calibration.json."""
    rows = registered_calibration_rows(calibration._registry_payload(source_root))
    return MappingProxyType(
        {
            identity: "checked" if row["control_screen_met"] is True else "no_evidence"
            for identity, row in rows.items()
            if include is None or include(identity)
        }
    )


def assert_calibration_closure(
    source_root: Path,
    observed: Mapping[CalibratedRoleIdentity, Literal["checked", "no_evidence"]],
    *,
    include: Callable[[CalibratedRoleIdentity], bool] | None = None,
) -> Mapping[CalibratedRoleIdentity, Literal["checked", "no_evidence"]]:
    """Assert observed role identities and dispositions match calibration.json exactly."""
    expected = expected_calibration_dispositions(source_root, include=include)
    missing = len(set(expected) - set(observed))
    extra = len(set(observed) - set(expected))
    mismatched = sum(
        1 for identity in set(expected) & set(observed) if observed[identity] != expected[identity]
    )
    if missing or extra or mismatched:
        raise CanonicalReferenceError(
            "calibration role closure differs: "
            f"missing={missing}, extra={extra}, mismatched={mismatched}"
        )
    return expected
