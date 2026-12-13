"""Strict deterministic canonical-JSON codec for internal graph tolerance assets."""

from dataclasses import fields, is_dataclass
from typing import cast

import numpy as np

from ..data_type import require_numeric_mode
from ..errors import CanonicalReferenceError
from .tolerance_asset_codec_records import (
    closed_record,
    comparison_from_json,
    generation_contribution_from_json,
    phase_from_json,
    route_requirement_from_json,
    string_value,
)
from .tolerance_asset_records import GraphPhaseToleranceAsset
from .tolerance_asset_validation import validate_tolerance_asset
from .tolerance_contract import (
    GRAPH_PHASE_TOLERANCE_KIND,
    ToleranceJsonCodecSpec,
    _parse_tolerance_json_integer,
    canonical_tolerance_bytes,
    decode_canonical_tolerance_json,
    tolerance_payload_sha256,
    unwrap_tolerance_payload,
    wrap_tolerance_payload,
)

_TOLERANCE_JSON_SPEC = ToleranceJsonCodecSpec(
    role="tolerance asset",
    payload_role="tolerance asset payload",
    utf8_role="tolerance asset",
    field_role="tolerance asset",
    bytes_role="tolerance asset",
    invalid_json_message="tolerance asset payload must be valid JSON",
    parse_int=_parse_tolerance_json_integer,
)
_DECIMAL_STRING_FIELDS = frozenset(
    {
        "allowed_fraction_denominator",
        "allowed_fraction_numerator",
        "cancellation_exempt_flat_indices",
        "element_count",
        "permitted_count",
    }
)


def _json_value(value: object, field_name: str | None = None) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_value(getattr(value, field.name), field.name)
            for field in fields(value)
        }
    if isinstance(value, np.ndarray):
        return cast(object, value.tolist())
    if type(value) is tuple:
        return [_json_value(item, field_name) for item in cast(tuple[object, ...], value)]
    if type(value) is int and field_name in _DECIMAL_STRING_FIELDS:
        return str(value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise CanonicalReferenceError("tolerance asset contains an unsupported typed value")


def _tolerance_payload_to_json(value: GraphPhaseToleranceAsset) -> dict[str, object]:
    if type(value) is not GraphPhaseToleranceAsset:
        raise CanonicalReferenceError("tolerance asset must use its exact type")
    validate_tolerance_asset(value)
    return cast(dict[str, object], _json_value(value))


def tolerance_asset_to_json(value: GraphPhaseToleranceAsset) -> dict[str, object]:
    """Map one exact typed asset to its closed versioned wrapper."""

    return wrap_tolerance_payload(
        GRAPH_PHASE_TOLERANCE_KIND,
        _tolerance_payload_to_json(value),
    )


def _canonical_bytes(value: object) -> bytes:
    return canonical_tolerance_bytes(value, role="tolerance asset")


def encode_tolerance_asset(value: GraphPhaseToleranceAsset) -> bytes:
    """Encode one closed asset as RFC 8785 bytes without a trailing newline."""

    return _canonical_bytes(tolerance_asset_to_json(value))


def tolerance_asset_sha256(payload: bytes) -> str:
    """Return the lowercase SHA-256 of exact graph-tolerance bytes."""

    return tolerance_payload_sha256(payload, payload_role="tolerance asset payload")


def _array(value: object, role: str) -> list[object]:
    if type(value) is not list:
        raise CanonicalReferenceError(f"{role} must be an array")
    return value


def tolerance_asset_from_json(value: object) -> GraphPhaseToleranceAsset:
    """Map one closed parsed JSON object to a validated typed phase asset."""

    document = closed_record(
        unwrap_tolerance_payload(value, GRAPH_PHASE_TOLERANCE_KIND),
        GraphPhaseToleranceAsset,
        "tolerance asset",
    )
    asset = GraphPhaseToleranceAsset(
        asset_version=string_value(document["asset_version"], "asset version"),
        tolerance_decision_id=string_value(document["tolerance_decision_id"], "decision ID"),
        phase=phase_from_json(document["phase"]),
        numeric_mode=require_numeric_mode(document["numeric_mode"]),
        comparisons=tuple(
            comparison_from_json(item)
            for item in _array(document["comparisons"], "asset comparisons")
        ),
        generation_route_contributions=tuple(
            generation_contribution_from_json(item)
            for item in _array(
                document["generation_route_contributions"],
                "generation route contributions",
            )
        ),
        route_envelope_requirements=tuple(
            route_requirement_from_json(item)
            for item in _array(document["route_envelope_requirements"], "route requirements")
        ),
    )
    validate_tolerance_asset(asset)
    return asset


def decode_tolerance_asset(
    payload: bytes, *, expected_byte_count: int, expected_sha256: str
) -> GraphPhaseToleranceAsset:
    """Authenticate, strictly decode, and canonical-roundtrip one phase asset."""

    decoded = decode_canonical_tolerance_json(
        payload,
        expected_byte_count,
        expected_sha256,
        _TOLERANCE_JSON_SPEC,
    )
    return tolerance_asset_from_json(decoded)


__all__ = [
    "decode_tolerance_asset",
    "encode_tolerance_asset",
    "tolerance_asset_from_json",
    "tolerance_asset_sha256",
    "tolerance_asset_to_json",
]
