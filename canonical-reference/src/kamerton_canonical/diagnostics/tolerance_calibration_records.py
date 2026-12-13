"""Authenticated empirical judge records and fixed store/count validation."""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast, final

import numpy as np
from numpy.typing import NDArray

from ..data_type import Float64Tensor, NumericMode, immutable_float64_tensor
from ..data_type.bfloat16 import float64_from_bfloat16_bits
from ..errors import CanonicalReferenceError
from ..tensorpack import TensorDType, TensorRecord
from .norm2 import scaled_rms_norm
from .tolerance_asset_codec import encode_tolerance_asset, tolerance_asset_sha256
from .tolerance_asset_records import ComparisonToleranceAsset, GraphPhaseToleranceAsset
from .tolerance_numeric import NumericComparisonDiagnostic

type CalibratedCaseIdentity = tuple[str, str, NumericMode]
type CalibratedRoleIdentity = tuple[str, str, NumericMode, str, str, str]
_PROFILE_COUNT = 4
_SHA256_HEX_LENGTH = 64


def is_calibrated_role_identity(identity: Sequence[str]) -> bool:
    """Select BF16-mode roles and explicitly admitted FP32 master roles."""
    _case_id, _roster_id, numeric_mode, _phase_id, family, _stored_name = identity
    return numeric_mode == "bf16" or (numeric_mode == "fp32" and family == "masters")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CalibratedToleranceScope:
    """Stable case selection beside its authenticated manifest provenance and phase.

    The optional physical data directory is read custody only, never a case/role identity
    or report-schema field. Source-owned registries still use source_root.
    """

    source_root: Path
    case_id: str
    roster_id: str
    case_manifest_sha256: str
    phase_id: str
    numeric_mode: NumericMode
    manifest_payload: bytes = field(repr=False, compare=False)
    calibration_data_directory: Path | None = field(default=None, repr=False, compare=False)
    flushes_subnormals: bool = False

    def __post_init__(self) -> None:
        """Authenticate transport labels once, before an immutable scope reaches a judge.

        The caller decodes the full CaseManifest in its owning runner. Diagnostics only
        binds that same authenticated wire payload; it never imports a runner decoder.
        """
        if (
            not isinstance(self.source_root, Path)
            or type(self.phase_id) is not str
            or type(self.flushes_subnormals) is not bool
        ):
            raise CanonicalReferenceError("calibrated scope context is invalid")
        directory = self.calibration_data_directory
        if directory is not None and (
            not isinstance(directory, Path)
            or not directory.is_absolute()
            or not directory.is_dir()
            or directory.resolve(strict=True) != directory
        ):
            raise CanonicalReferenceError(
                "calibrated data directory must be absolute without symlinks"
            )
        if hashlib.sha256(self.manifest_payload).hexdigest() != self.case_manifest_sha256:
            raise CanonicalReferenceError("calibrated scope manifest identity differs")
        manifest = _object(json.loads(self.manifest_payload), "scope manifest")
        if (
            manifest.get("contract_id") != "kamerton:case_manifest:1.0"
            or (manifest.get("case_id"), manifest.get("roster_id"), manifest.get("numeric_mode"))
            != self.case_identity
            or not self.phase_id
            or not any(
                cast(str, _object(artifact, "manifest artifact")["role"]).startswith(
                    self.phase_id + "_"
                )
                for artifact in cast(list[dict[str, Any]], manifest["artifacts"])
            )
        ):
            raise CanonicalReferenceError("calibrated scope labels differ from manifest")

    @property
    def case_identity(self) -> CalibratedCaseIdentity:
        """Select by declared case semantics, never a fingerprint of its numbers."""
        return self.case_id, self.roster_id, self.numeric_mode

    def role_identity(self, family: str, name: str) -> CalibratedRoleIdentity:
        """Keep every calibration scoped to its own phase, family and stored role."""
        return (*self.case_identity, self.phase_id, family, name)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CalibratedCanonicalReference:
    """Exact stored-answer contract, without copying its tensor into calibration data."""

    name: str
    dtype: TensorDType
    shape: tuple[int, ...]
    payload_sha256: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CalibratedRoleTolerance:
    """One authenticated current H1-centered role and its existing owning asset."""

    identity: CalibratedRoleIdentity
    scope: CalibratedToleranceScope
    owning_asset_sha256: str
    comparison_id: str
    canonical: CalibratedCanonicalReference
    center: TensorRecord | None
    exact_kind: Literal["zero", "cohort"] | None
    limit: float
    maximum_rms_error: float
    maximum_store_error: float
    floor: float
    permitted_count: int | None
    analytic_permitted_count: int | None
    disclosures: tuple[str, ...]

    @property
    def family(self) -> str:
        _case_id, _roster_id, _numeric_mode, _phase_id, family, _stored_name = self.identity
        return family

    @property
    def stored_name(self) -> str:
        _case_id, _roster_id, _numeric_mode, _phase_id, _family, stored_name = self.identity
        return stored_name


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CalibratedComparisonDiagnostic(NumericComparisonDiagnostic):
    """Calibrated companion fields extending the base numeric comparison diagnostic."""

    role_identity: CalibratedRoleIdentity
    center_payload_sha256: str
    canonical_payload_sha256: str
    reference_l2_norm: float
    error_l2_norm: float | None
    maximum_profile_rms_error: float
    maximum_profile_store_error: float
    profile_margin: float
    observed_margin: float | None
    storage_floor: float
    element_count: int
    disclosures: tuple[str, ...]


def authenticated_calibrated_comparison(
    role: CalibratedRoleTolerance, asset: GraphPhaseToleranceAsset | None
) -> ComparisonToleranceAsset | None:
    """Join the actual authenticated owning asset and preserve every discrete gate."""
    if role.canonical.dtype is not TensorDType.BF16:
        return None
    if (
        asset is None
        or tolerance_asset_sha256(encode_tolerance_asset(asset)) != role.owning_asset_sha256
    ):
        raise CanonicalReferenceError("calibrated owning BF16 asset identity differs")
    comparison = next(row for row in asset.comparisons if row.comparison_id == role.comparison_id)
    if (
        comparison.shape != role.canonical.shape
        or comparison.bfloat16_discrete_gate is None
        or comparison.bfloat16_discrete_gate.permitted_count != role.analytic_permitted_count
    ):
        raise CanonicalReferenceError("calibrated owning BF16 discrete gate differs")
    return comparison


def _canonical_reference(value: object) -> CalibratedCanonicalReference:
    """Parse one current stored-answer reference at the file boundary."""
    row = _object(value, "canonical reference")
    if set(row) != {"name", "dtype", "shape", "payload_sha256"}:
        raise CanonicalReferenceError("calibrated canonical reference fields differ")
    name, dtype, shape, digest = row["name"], row["dtype"], row["shape"], row["payload_sha256"]
    if (
        type(name) is not str
        or not name
        or dtype not in ("fp32", "bf16")
        or not isinstance(shape, (list, tuple))
        or any(type(extent) is not int or extent < 1 for extent in shape)
        or type(digest) is not str
        or len(digest) != _SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise CanonicalReferenceError("calibrated canonical reference contract differs")
    return CalibratedCanonicalReference(
        name=name,
        dtype=TensorDType.FP32 if dtype == "fp32" else TensorDType.BF16,
        shape=tuple(shape),
        payload_sha256=digest,
    )


def canonical_stored_record(
    reference: CalibratedCanonicalReference,
    values: Float64Tensor,
    codes: NDArray[np.uint16] | None,
) -> TensorRecord:
    """Authenticate the caller's existing C at its prescribed stored-word boundary."""
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.dtype(np.float64)
        or values.shape != reference.shape
        or not bool(np.isfinite(values).all())
    ):
        raise CanonicalReferenceError("calibrated canonical tensor contract differs")
    if reference.dtype is TensorDType.BF16:
        if (
            type(codes) is not np.ndarray
            or codes.dtype != np.dtype(np.uint16)
            or codes.shape != reference.shape
        ):
            raise CanonicalReferenceError("calibrated canonical BF16 codes differ")
        payload = codes.astype("<u2", copy=False).tobytes()
    else:
        if codes is not None:
            raise CanonicalReferenceError("calibrated canonical FP32 store has BF16 codes")
        with np.errstate(over="ignore", invalid="ignore"):
            payload = values.astype("<f4").tobytes()
    record = TensorRecord(
        name=reference.name, dtype=reference.dtype, shape=reference.shape, payload=payload
    )
    if (
        not _candidate_store_matches(record, values, codes)
        or hashlib.sha256(payload).hexdigest() != reference.payload_sha256
    ):
        raise CanonicalReferenceError("calibrated canonical stored words differ")
    return record


def _object(value: object, role: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CanonicalReferenceError(f"calibrated {role} must be an object")
    return cast(Mapping[str, object], value)


def _record(value: object) -> TensorRecord:
    row = _object(value, "stored record")
    if set(row) != {"name", "dtype", "shape", "payload_hex", "payload_sha256"}:
        raise CanonicalReferenceError("calibrated stored record fields differ")
    name, dtype, shape, encoded = row["name"], row["dtype"], row["shape"], row["payload_hex"]
    if (
        type(name) is not str
        or dtype not in ("fp32", "bf16")
        or not isinstance(shape, list)
        or any(type(extent) is not int or extent < 1 for extent in shape)
    ):
        raise CanonicalReferenceError("calibrated stored record contract differs")
    if type(encoded) is not str:
        raise CanonicalReferenceError("calibrated stored record payload is malformed")
    payload = bytes.fromhex(encoded)
    if hashlib.sha256(payload).hexdigest() != row["payload_sha256"]:
        raise CanonicalReferenceError("calibrated stored record digest differs")
    expected = math.prod(shape) * (4 if dtype == "fp32" else 2)
    if not payload or len(payload) != expected:
        raise CanonicalReferenceError("calibrated stored record extent differs")
    return TensorRecord(
        name=name,
        dtype=TensorDType.FP32 if dtype == "fp32" else TensorDType.BF16,
        shape=tuple(shape),
        payload=payload,
    )


def calibrated_record_values(
    record: TensorRecord,
) -> tuple[Float64Tensor, NDArray[np.uint16] | None]:
    """Interpret only prescribed FP32/BF16 stores using the existing codec."""

    if type(record) is not TensorRecord:
        raise CanonicalReferenceError("calibrated comparison needs an exact stored record")
    if record.dtype is TensorDType.FP32:
        value = np.frombuffer(record.payload, dtype="<f4").reshape(record.shape)
        return immutable_float64_tensor(value.astype(np.float64)), None
    if record.dtype is TensorDType.BF16:
        codes = np.frombuffer(record.payload, dtype="<u2").reshape(record.shape)
        values = np.fromiter(
            (float64_from_bfloat16_bits(int(code)) for code in codes.reshape(-1)),
            dtype=np.float64,
            count=codes.size,
        ).reshape(codes.shape)
        return immutable_float64_tensor(values), codes
    raise CanonicalReferenceError("calibrated comparison storage is unsupported")


def _candidate_store_matches(
    center: TensorRecord,
    candidate: Float64Tensor,
    codes: NDArray[np.uint16] | None,
) -> bool:
    if center.dtype is TensorDType.FP32:
        if codes is not None:
            return False
        with np.errstate(over="ignore", invalid="ignore"):
            decoded = candidate.astype(np.float32).astype(np.float64)
    else:
        if (
            type(codes) is not np.ndarray
            or codes.dtype != np.dtype(np.uint16)
            or codes.shape != center.shape
        ):
            return False
        decoded = np.fromiter(
            (float64_from_bfloat16_bits(int(code)) for code in codes.reshape(-1)),
            dtype=np.float64,
            count=codes.size,
        ).reshape(codes.shape)
    return bool(
        np.array_equal(
            np.ascontiguousarray(candidate).view(np.uint64),
            np.ascontiguousarray(decoded).view(np.uint64),
        )
    )


def _allowance(row: Mapping[str, object]) -> tuple[float, float, float, float]:
    if row["check_type"] == "cohort":
        if any(
            row[field] is not None
            for field in (
                "limit",
                "maximum_profile_rms_error",
                "maximum_profile_store_error",
                "storage_floor",
            )
        ):
            raise CanonicalReferenceError("cohort comparisons cannot have empirical allowances")
        return 0.0, 0.0, 0.0, 0.0
    limit, distance, maximum, floor = (
        _finite(row[field])
        for field in (
            "limit",
            "maximum_profile_rms_error",
            "maximum_profile_store_error",
            "storage_floor",
        )
    )
    if limit != max(1.10 * distance, floor):
        raise CanonicalReferenceError("calibrated allowance formula differs")
    return limit, distance, maximum, floor


def require_center_allowance(role: CalibratedRoleTolerance, center: TensorRecord) -> None:
    """Validate the unchanged storage floor once the actual H1 center is materialized."""
    if role.exact_kind == "cohort":
        return
    values, _ = calibrated_record_values(center)
    storage = "bf16" if center.dtype is TensorDType.BF16 else "fp32"
    expected = (1.6e-2 if storage == "bf16" else 1.3e-6) * scaled_rms_norm(values, "H1")
    if role.floor != expected or role.limit != max(1.10 * role.maximum_rms_error, expected):
        raise CanonicalReferenceError("calibrated allowance does not match its stored center")


def _finite(value: object) -> float:
    if type(value) not in (int, float):
        raise CanonicalReferenceError("calibrated allowance must be a number")
    result = float(cast(float, value))
    if not math.isfinite(result) or result < 0:
        raise CanonicalReferenceError("calibrated allowance must be finite and nonnegative")
    return result


def _count(
    row: Mapping[str, object], canonical: CalibratedCanonicalReference
) -> tuple[int | None, int | None]:
    value = row["bf16_count"]
    if canonical.dtype is not TensorDType.BF16:
        if value is not None:
            raise CanonicalReferenceError("FP32 stored roles cannot carry BF16 counts")
        return None, None
    count = _object(value, "BF16 count")
    if set(count) != {
        "permitted_count",
        "analytic_permitted_count",
        "empirical_permitted_count",
        "variant_mismatch_counts",
    }:
        raise CanonicalReferenceError("BF16 count fields differ")
    permitted, original, empirical = (
        count[field]
        for field in ("permitted_count", "analytic_permitted_count", "empirical_permitted_count")
    )
    variants = count["variant_mismatch_counts"]
    extent = math.prod(canonical.shape)
    if any(
        type(item) is not int or item < 0 or item > extent
        for item in (permitted, original, empirical)
    ) or (
        not isinstance(variants, (list, tuple))
        or len(variants) != _PROFILE_COUNT
        or any(type(item) is not int or item < 0 or item > extent for item in variants)
    ):
        raise CanonicalReferenceError("BF16 counts must use finite integer extents")
    permitted, original, empirical = cast(int, permitted), cast(int, original), cast(int, empirical)
    variants = cast(tuple[int, ...] | list[int], variants)
    if empirical != math.ceil(1.10 * max(variants)) or permitted != max(original, empirical):
        raise CanonicalReferenceError("BF16 count is not its own fixed-profile formula")
    return permitted, original
