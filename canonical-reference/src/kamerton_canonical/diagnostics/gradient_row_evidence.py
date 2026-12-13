"""Resolve authenticated row calibration beside, never instead of, the existing tensor judge."""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any, cast, final

import rfc8785

from ..errors import CanonicalReferenceError
from .gradient_row_tolerance import GradientRowAllowance, GradientRowDiagnostic
from .tolerance_calibration_records import (
    CalibratedComparisonDiagnostic,
    CalibratedToleranceScope,
    _object,
    is_calibrated_role_identity,
)
from .tolerance_contract import _parse_tolerance_json_integer
from .tolerance_numeric import (
    GradientRowComparisonDiagnostic,
    NumericComparisonDiagnostic,
    require_gradient_rows,
)

GRADIENT_ROW_CALIBRATION_PATH = (
    "canonical-reference/src/kamerton_canonical/diagnostics/gradient_row_calibration.json"
)
# Filled only from the actual current-context reference collection, never old-case relabelling.
GRADIENT_ROW_CALIBRATION_SHA256: str | None = (
    "855033dcad3ce65080c0ff0529472176d73b496ed626b9d82285866460714011"
)
GRADIENT_ROW_CALIBRATION_SCHEMA = "kamerton:gradient_row_calibration:1.0"
_ROLE_IDENTITY_PARTS = 6  # case, roster, mode, phase, family and stored name.
_SHA256_HEX_LENGTH = 64
_MATRIX_RANK = 2
_BELOW_HEAD_WEIGHT = re.compile(
    r"(?:input_projection|blocks\.[0-9]{8}\.(?:up_projection|gate_projection|down_projection))\.weight\Z"
)
_ROW_FIELDS = frozenset(
    {
        "identity",
        "scenario",
        "control_screen_met",
        "shape",
        "canonical_payload_sha256",
        "center_payload_sha256",
        "profile_payload_sha256s",
        "row_bounds",
    }
)
_BOUND_COLUMNS = frozenset(
    {"element_count", "reference_rms", "maximum_profile_rms_error", "storage_floor", "limit"}
)
_PROFILE_LABELS = ("A", "P", "F", "T")
_PROFILE_LABEL_SET = frozenset(_PROFILE_LABELS)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GradientRowEvidence:
    """Carry authenticated columnar row bounds and payload SHA-256 bindings."""

    shape: tuple[int, int]
    canonical_payload_sha256: str
    center_payload_sha256: str
    bounds: tuple[GradientRowAllowance, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _ParsedRowRegistry:
    """Immutable byte-cached view of the authenticated gradient-row registry."""

    decision_id: str
    rows: tuple[tuple[tuple[str, ...], Mapping[str, object]], ...]


def _authenticated(path: Path, digest: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise CanonicalReferenceError("gradient-row evidence must be a regular file")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise CanonicalReferenceError("gradient-row evidence identity differs")
    return payload


def _require_not_checked_inventory(scope: Mapping[str, object]) -> None:
    inventory = scope.get("not_checked_inventory")
    if type(inventory) is not list or not inventory:
        raise CanonicalReferenceError("tolerance policy lacks its not-checked inventory")
    identities = []
    for row in inventory:
        if (
            type(row) is not list
            or len(row) != _ROLE_IDENTITY_PARTS
            or any(type(part) is not str or not part for part in row)
            or row[2] != "fp32"
            or row[4] != "masters"
            or row[5].endswith(".master_parameter")
        ):
            raise CanonicalReferenceError("tolerance policy has a malformed not-checked identity")
        identities.append(tuple(row))
    if len(set(identities)) != len(identities):
        raise CanonicalReferenceError("tolerance policy not-checked identities are duplicated")


def _policy_payload(source_root: Path) -> bytes:
    path = source_root / "spec/decisions/TOL-001.json"
    if path.is_symlink() or not path.is_file():
        raise CanonicalReferenceError("tolerance policy must be a regular file")
    return path.read_bytes()


def _decode_policy_document(payload: bytes) -> Mapping[str, object]:
    try:
        document = _object(
            json.loads(payload.decode("utf-8"), parse_int=_parse_tolerance_json_integer), "policy"
        )
        # Any: parsed policy JSON contains heterogeneous normative values and descriptive text.
        if rfc8785.dumps(cast(Any, document)) != payload:
            raise CanonicalReferenceError("tolerance policy must use canonical JSON")
    except (UnicodeDecodeError, ValueError, rfc8785.CanonicalizationError) as error:
        raise CanonicalReferenceError("tolerance policy is not canonical finite JSON") from error
    return document


def comparison_policy(source_root: Path) -> Mapping[str, object]:
    """Read the current canonical selector; review governs its source, not a byte pin."""
    document = _decode_policy_document(_policy_payload(source_root))
    if document.get("decision_id") != "TOL-001":
        raise CanonicalReferenceError("tolerance policy identifies a different law")
    scope = _object(_object(document["normative_value"], "policy")["scope"], "scope")
    selected = scope.get("calibrated_inventory")
    if type(selected) is not list or not selected:
        raise CanonicalReferenceError("tolerance policy lacks a finite selected inventory")
    identities = []
    for row in selected:
        if (
            type(row) is not list
            or len(row) != _ROLE_IDENTITY_PARTS
            or any(type(part) is not str or not part for part in row)
            or not is_calibrated_role_identity(row)
        ):
            raise CanonicalReferenceError("tolerance policy has a malformed selected identity")
        identities.append(tuple(row))
    if len(set(identities)) != len(identities):
        raise CanonicalReferenceError("tolerance policy selected identities are duplicated")
    _require_not_checked_inventory(scope)
    return document


def _stored_name(name: str) -> str:
    return name.removesuffix("_gradient") if name.endswith(".weight_gradient") else name


def _require_sha256(value: object, role: str) -> str:
    if (
        type(value) is not str
        or len(value) != _SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise CanonicalReferenceError(f"gradient-row {role} digest is malformed")
    return value


def _nonnegative_column(value: object, expected_rows: int, name: str) -> tuple[float, ...]:
    if type(value) is not list or len(value) != expected_rows:
        raise CanonicalReferenceError(f"gradient-row {name} column coverage differs")
    parsed: list[float] = []
    for item in value:
        if type(item) not in (int, float):
            raise CanonicalReferenceError(f"gradient-row {name} must be numeric")
        number = float(cast(float, item))
        if not math.isfinite(number) or number < 0.0:
            raise CanonicalReferenceError(f"gradient-row {name} must be finite and nonnegative")
        parsed.append(number)
    return tuple(parsed)


def _index_row_registry(raw: object) -> tuple[tuple[tuple[str, ...], Mapping[str, object]], ...]:
    if type(raw) is not list or not raw:
        raise CanonicalReferenceError("row registry is empty or malformed")
    indexed: list[tuple[tuple[str, ...], Mapping[str, object]]] = []
    seen: set[tuple[str, ...]] = set()
    for item in raw:
        row = _object(item, "row calibration")
        raw_identity = row.get("identity")
        if (
            type(raw_identity) is not list
            or len(raw_identity) != _ROLE_IDENTITY_PARTS
            or any(type(part) is not str or not part for part in raw_identity)
        ):
            raise CanonicalReferenceError("row calibration identity is malformed")
        key = tuple(raw_identity)
        if key in seen:
            raise CanonicalReferenceError("row calibration identities are duplicated")
        seen.add(key)
        indexed.append((key, row))
    return tuple(indexed)


@lru_cache(maxsize=1)
def _parsed_row_registry(payload: bytes) -> _ParsedRowRegistry:
    try:
        document = _object(
            json.loads(payload.decode("utf-8"), parse_int=_parse_tolerance_json_integer),
            "row registry",
        )
    except (UnicodeDecodeError, ValueError) as error:
        raise CanonicalReferenceError("row registry is not valid finite JSON") from error
    if set(document) != {"schema", "decision_id", "rows"}:
        raise CanonicalReferenceError("row registry policy identity differs")
    if document["schema"] != GRADIENT_ROW_CALIBRATION_SCHEMA:
        raise CanonicalReferenceError("row registry schema differs")
    try:
        # Any: closed parsed JSON document has heterogeneous scalar/list members.
        if rfc8785.dumps(cast(Any, document)) != payload:
            raise CanonicalReferenceError("row registry must use canonical JSON")
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError("row registry is not canonical JSON") from error
    decision_id = document["decision_id"]
    if type(decision_id) is not str:
        raise CanonicalReferenceError("row registry is empty or malformed")
    return _ParsedRowRegistry(decision_id=decision_id, rows=_index_row_registry(document["rows"]))


def _row_selection(scope: CalibratedToleranceScope, name: str) -> Mapping[str, object]:
    if GRADIENT_ROW_CALIBRATION_SHA256 is None:
        raise CanonicalReferenceError("current-context row calibration is not installed")
    payload = _authenticated(
        scope.source_root / GRADIENT_ROW_CALIBRATION_PATH, GRADIENT_ROW_CALIBRATION_SHA256
    )
    registry = _parsed_row_registry(payload)
    if registry.decision_id != comparison_policy(scope.source_root)["decision_id"]:
        raise CanonicalReferenceError("row registry policy identity differs")
    identity = (*scope.case_identity, scope.phase_id, "graph", name)
    selected = [row for key, row in registry.rows if key == identity]
    if len(selected) != 1:
        raise CanonicalReferenceError("required current gradient row calibration is absent")
    row = selected[0]
    if set(row) != _ROW_FIELDS:
        raise CanonicalReferenceError("row calibration fields are incomplete or unknown")
    if row["scenario"] != scope.roster_id:
        raise CanonicalReferenceError("row calibration scenario identity differs")
    return row


def _no_row_verdict_positions(policy: Mapping[str, object]) -> frozenset[tuple[str, str, str]]:
    normative = _object(policy["normative_value"], "policy")
    refinement = _object(normative["below_head_gradient_rows"], "row policy")
    raw_positions = refinement.get("no_row_verdict_positions")
    if type(raw_positions) is not list:
        raise CanonicalReferenceError("row policy no_row_verdict_positions is malformed")
    positions: set[tuple[str, str, str]] = set()
    for entry in raw_positions:
        item = _object(entry, "no-row-verdict position")
        if set(item) != {"scenario", "phase", "stored_name"}:
            raise CanonicalReferenceError("row policy position fields are incomplete or unknown")
        scenario, phase, stored_name = item["scenario"], item["phase"], item["stored_name"]
        if any(type(part) is not str or not part for part in (scenario, phase, stored_name)):
            raise CanonicalReferenceError("row policy position fields must be nonempty strings")
        positions.add((cast(str, scenario), cast(str, phase), cast(str, stored_name)))
    return frozenset(positions)


@lru_cache(maxsize=4)
def _parsed_no_row_verdict_positions(payload: bytes) -> frozenset[tuple[str, str, str]]:
    return _no_row_verdict_positions(_decode_policy_document(payload))


def _row_verdict_active(
    row: Mapping[str, object],
    scope: CalibratedToleranceScope,
    name: str,
    excluded_positions: frozenset[tuple[str, str, str]],
) -> bool:
    if type(row["control_screen_met"]) is not bool:
        raise CanonicalReferenceError("gradient-row control disposition must be explicit")
    excluded = (cast(str, row["scenario"]), scope.phase_id, name) in excluded_positions
    if row["control_screen_met"] is not True:
        if excluded:
            return False
        raise CanonicalReferenceError("required gradient-row controls do not reject")
    if excluded:
        raise CanonicalReferenceError("row calibration control disposition contradicts policy")
    return True


def _row_records(
    scope: CalibratedToleranceScope,
    name: str,
) -> GradientRowEvidence | None:
    row = _row_selection(scope, name)
    excluded_positions = _parsed_no_row_verdict_positions(_policy_payload(scope.source_root))
    active = _row_verdict_active(row, scope, name, excluded_positions)
    raw_shape = row["shape"]
    if (
        type(raw_shape) is not list
        or len(raw_shape) != _MATRIX_RANK
        or any(type(extent) is not int or extent < 1 for extent in raw_shape)
    ):
        raise CanonicalReferenceError("row calibration shape must be a positive 2D matrix")
    rows_count, cols_count = cast(int, raw_shape[0]), cast(int, raw_shape[1])
    canonical_sha = _require_sha256(row["canonical_payload_sha256"], "canonical")
    center_sha = _require_sha256(row["center_payload_sha256"], "center")
    profiles = _object(row["profile_payload_sha256s"], "A/P/F/T digests")
    if set(profiles) != _PROFILE_LABEL_SET:
        raise CanonicalReferenceError("row calibration requires the exact A/P/F/T set")
    for label in _PROFILE_LABELS:
        _require_sha256(profiles[label], f"profile {label}")
    raw_bounds = _object(row["row_bounds"], "row bounds")
    if set(raw_bounds) != _BOUND_COLUMNS:
        raise CanonicalReferenceError("row bounds fields differ")
    element_count = raw_bounds["element_count"]
    if type(element_count) is not int or element_count != cols_count:
        raise CanonicalReferenceError("row element count differs from matrix shape")
    references = _nonnegative_column(raw_bounds["reference_rms"], rows_count, "reference_rms")
    spreads = _nonnegative_column(
        raw_bounds["maximum_profile_rms_error"], rows_count, "maximum_profile_rms_error"
    )
    floors = _nonnegative_column(raw_bounds["storage_floor"], rows_count, "storage_floor")
    limits = _nonnegative_column(raw_bounds["limit"], rows_count, "limit")
    if not active:
        return None
    bounds = tuple(
        GradientRowAllowance(
            row_index=index,
            element_count=cols_count,
            reference_rms=references[index],
            maximum_profile_rms_error=spreads[index],
            storage_floor=floors[index],
            limit=limits[index],
        )
        for index in range(rows_count)
    )
    return GradientRowEvidence(
        shape=(rows_count, cols_count),
        canonical_payload_sha256=canonical_sha,
        center_payload_sha256=center_sha,
        bounds=bounds,
    )


def resolve_gradient_row_evidence(
    scope: CalibratedToleranceScope | None, name: str
) -> GradientRowEvidence | None:
    """Select only the stamped row law and the exact authenticated columnar bounds."""
    stored_name = _stored_name(name)
    if _BELOW_HEAD_WEIGHT.fullmatch(stored_name) is None:
        return None
    if scope is not None and scope.numeric_mode == "fp32":
        return None
    source_root = Path(__file__).resolve().parents[4] if scope is None else scope.source_root
    policy = comparison_policy(source_root)
    if scope is None:
        raise CanonicalReferenceError("required gradient-row scope is missing")
    normative = _object(policy["normative_value"], "policy")
    selected = _object(normative["scope"], "scope")["calibrated_inventory"]
    identity = [*scope.case_identity, scope.phase_id, "graph", stored_name]
    if identity not in cast(list[list[str]], selected):
        return None
    return _row_records(scope, stored_name)


def gradient_row_diagnostic(
    evidence: GradientRowEvidence,
    *,
    rows: tuple[GradientRowDiagnostic, ...],
    canonical_matches: bool,
    diagnostic: NumericComparisonDiagnostic,
) -> GradientRowComparisonDiagnostic:
    """Authenticate evaluated row outcomes and compose them without numeric evaluation."""
    if tuple(row.allowance for row in rows) != evidence.bounds:
        raise CanonicalReferenceError("row calibration bounds coverage differs")
    if not canonical_matches:
        raise CanonicalReferenceError("gradient-row canonical payload identity differs")
    if isinstance(diagnostic, CalibratedComparisonDiagnostic):
        if diagnostic.canonical_payload_sha256 != evidence.canonical_payload_sha256:
            raise CanonicalReferenceError("whole-matrix and row canonical payloads differ")
        if diagnostic.center_payload_sha256 != evidence.center_payload_sha256:
            raise CanonicalReferenceError("whole-matrix and row centers differ")
    combined = require_gradient_rows(diagnostic, rows)
    return GradientRowComparisonDiagnostic(
        **{
            field.name: getattr(combined, field.name)
            for field in fields(NumericComparisonDiagnostic)
        },
        whole_tensor=diagnostic,
        row_comparisons=rows,
        discrimination_status="controls_met",
    )


__all__ = [
    "GRADIENT_ROW_CALIBRATION_PATH",
    "GRADIENT_ROW_CALIBRATION_SCHEMA",
    "GRADIENT_ROW_CALIBRATION_SHA256",
    "GradientRowComparisonDiagnostic",
    "GradientRowEvidence",
    "comparison_policy",
    "gradient_row_diagnostic",
    "resolve_gradient_row_evidence",
]
