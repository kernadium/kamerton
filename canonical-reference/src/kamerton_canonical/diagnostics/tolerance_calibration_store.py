"""Current compact-calibration ingress and authenticated binary center records."""

import hashlib
import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import rfc8785

from ..errors import CanonicalReferenceError
from ..tensorpack import TensorPackResourceBudget, TensorRecord, decode_tensorpack
from .tolerance_calibration_records import (
    CalibratedRoleIdentity,
    CalibratedToleranceScope,
    _object,
    is_calibrated_role_identity,
)
from .tolerance_comparison_identity import calibrated_comparison_id
from .tolerance_contract import _parse_tolerance_json_integer

CALIBRATION_DATA_ROOT = "docs/evidence/goldens/tolerance-calibration"
_ROLE_IDENTITY_FIELD_COUNT = 6
_SHA256_HEX_LENGTH = 64
_TENSORPACK_RECORD_LIMIT = 1024


def _authenticated(path: Path, digest: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise CanonicalReferenceError("calibrated center is not a regular file")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise CanonicalReferenceError("calibrated center identity differs")
    return payload


def _immutable_json(value: object) -> object:
    """Own a parsed JSON snapshot without exposing mutable cached documents."""
    if isinstance(value, dict):
        return MappingProxyType({key: _immutable_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_immutable_json(item) for item in value)
    return value


def _registry_document(payload: bytes) -> tuple[list[object], list[object]]:
    """Parse the one current compact format from authenticated immutable bytes."""
    document = _object(json.loads(payload, parse_int=_parse_tolerance_json_integer), "registry")
    if set(document) != {
        "schema",
        "decision_id",
        "full_numerical_inputs",
        "center_tensorpacks",
        "rows",
    } or (
        document["schema"] != "kamerton:tolerance_calibration:1.0"
        or document["decision_id"] != "TOL-001"
    ):
        raise CanonicalReferenceError("calibrated registry contract or decision differs")
    # Any: the closed parsed JSON document has heterogeneous scalar/reference fields.
    if rfc8785.dumps(cast(Any, document)) != payload:
        raise CanonicalReferenceError("calibrated registry is not canonical JSON")
    inputs = _object(document["full_numerical_inputs"], "full numerical inputs")
    if set(inputs) != {"sha256", "byte_count"} or (
        type(inputs["sha256"]) is not str
        or len(inputs["sha256"]) != _SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in inputs["sha256"])
        or type(inputs["byte_count"]) is not int
        or inputs["byte_count"] < 1
    ):
        raise CanonicalReferenceError("calibrated full-input reference differs")
    rows, centers = document["rows"], document["center_tensorpacks"]
    if type(rows) is not list or not rows or type(centers) is not list:
        raise CanonicalReferenceError("calibrated registry inventory is incomplete")
    return rows, centers


def _parsed_row(
    value: object, centers: list[object]
) -> tuple[CalibratedRoleIdentity, Mapping[str, object]]:
    common = {
        "identity",
        "comparison_id",
        "owning_asset_sha256",
        "control_screen_met",
        "control_gaps",
    }
    numeric = {
        "canonical",
        "center_tensorpack",
        "check_type",
        "limit",
        "maximum_profile_rms_error",
        "maximum_profile_store_error",
        "storage_floor",
        "bf16_count",
        "disclosure",
    }
    row = dict(_object(value, "row"))
    identity, met, gaps = (
        row.get("identity"),
        row.get("control_screen_met"),
        row.get("control_gaps"),
    )
    if (
        type(identity) is not list
        or len(identity) != _ROLE_IDENTITY_FIELD_COUNT
        or any(type(part) is not str or not part for part in identity)
    ):
        raise CanonicalReferenceError("calibrated row identity is malformed")
    key = cast(CalibratedRoleIdentity, tuple(identity))
    if not is_calibrated_role_identity(key):
        raise CanonicalReferenceError("calibrated row identity is duplicated or unselected")
    if (
        type(met) is not bool
        or type(gaps) is not list
        or any(type(gap) is not str or not gap for gap in gaps)
        or bool(gaps) == met
    ):
        raise CanonicalReferenceError("calibrated control screen contract differs")
    if set(row) != (common | numeric if met else common):
        raise CanonicalReferenceError("calibrated row fields differ")
    if row["comparison_id"] != calibrated_comparison_id(key[4], key[5]):
        raise CanonicalReferenceError("calibrated comparison spelling differs")
    digest = row["owning_asset_sha256"]
    if (
        type(digest) is not str
        or len(digest) != _SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise CanonicalReferenceError("calibrated owning asset reference differs")
    if met:
        index = row["center_tensorpack"]
        if index is not None and (type(index) is not int or index < 0 or index >= len(centers)):
            raise CanonicalReferenceError("calibrated center index differs")
        row["_center_reference"] = None if index is None else centers[index]
    return key, cast(Mapping[str, object], _immutable_json(row))


@lru_cache(maxsize=1)
def registered_calibration_rows(
    payload: bytes,
) -> Mapping[CalibratedRoleIdentity, Mapping[str, object]]:
    """Cache only immutable authenticated bytes; root-specific center custody stays separate."""
    rows, centers = _registry_document(payload)
    result: dict[CalibratedRoleIdentity, Mapping[str, object]] = {}
    for value in rows:
        key, row = _parsed_row(value, centers)
        if key in result:
            raise CanonicalReferenceError("calibrated row identity is duplicated")
        result[key] = row
    return MappingProxyType(result)


@lru_cache(maxsize=32)
def _center_records(payload: bytes, digest: str) -> tuple[TensorRecord, ...]:
    return decode_tensorpack(
        payload,
        expected_sha256=digest,
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=len(payload),
            maximum_total_payload_byte_count=len(payload),
            maximum_tensor_count=_TENSORPACK_RECORD_LIMIT,
        ),
    )


def calibrated_center_record(
    scope: CalibratedToleranceScope, row: Mapping[str, object], name: str
) -> TensorRecord | None:
    context = row["_center_reference"]
    if context is None:
        return None
    group = _object(context, "center group")
    reference = _object(group["tensorpack"], "center tensorpack")
    digest, size = reference["sha256"], reference["byte_count"]
    if (
        set(group) != {"identity", "tensorpack", "record_count"}
        or group["identity"]
        != scope.role_identity(cast(tuple[str, ...], row["identity"])[4], name)[:5]
    ):
        raise CanonicalReferenceError("calibrated center group identity differs")
    if set(reference) != {"path", "sha256", "byte_count"} or (
        type(digest) is not str
        or len(digest) != _SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in digest)
        or type(size) is not int
        or size < 1
        or reference["path"] != f"objects/sha256/{digest[:2]}/{digest}"
    ):
        raise CanonicalReferenceError("calibrated center reference differs")
    base = (
        scope.source_root / CALIBRATION_DATA_ROOT
        if scope.calibration_data_directory is None
        else scope.calibration_data_directory
    )
    path = base / reference["path"]
    if (
        base.resolve(strict=True) != base
        or any(value.is_symlink() for value in (path, *path.parents[:3]))
        or path.stat().st_size != size
    ):
        raise CanonicalReferenceError("calibrated center custody or byte count differs")
    records = _center_records(_authenticated(path, digest), digest)
    if type(group["record_count"]) is not int or group["record_count"] != len(records):
        raise CanonicalReferenceError("calibrated center record count differs")
    matches = [record for record in records if record.name == name]
    if len(matches) != 1:
        raise CanonicalReferenceError("calibrated center stored role is missing or duplicated")
    return matches[0]
