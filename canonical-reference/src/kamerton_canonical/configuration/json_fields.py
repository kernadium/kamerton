"""Shared closed-object, payload-auth, and scalar validators for strict RFC-8785 codecs."""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from collections.abc import Callable
from dataclasses import Field, dataclass, fields
from typing import Any, ClassVar, Final, Protocol, cast, final

from ..errors import CanonicalReferenceError

_LOWERCASE_SHA256: Final = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


class _DataclassType(Protocol):
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CanonicalPayloadAuthSpec:
    """Role labels and error constructor for authenticating canonical UTF-8 JSON bytes."""

    role: str
    error_type: type[Exception] = CanonicalReferenceError
    payload_role: str | None = None
    bom_role: str | None = None
    count_label: str = "expected_byte_count"
    count_qualifier: str = "nonnegative integer"
    digest_label: str = "expected_sha256"
    reject_bom: bool = True


def authenticate_canonical_payload(
    payload: bytes,
    expected_byte_count: int,
    expected_sha256: str,
    spec: CanonicalPayloadAuthSpec,
) -> None:
    """Authenticate exact payload bytes, byte count, lowercase SHA-256, and optional BOM absence."""

    payload_role = spec.payload_role or f"{spec.role} payload"
    bom_role = spec.bom_role or spec.role
    if type(payload) is not bytes:
        raise spec.error_type(f"{payload_role} must be exact bytes")
    if type(expected_byte_count) is not int or expected_byte_count < 0:
        raise spec.error_type(f"{spec.count_label} must be a {spec.count_qualifier}")
    if type(expected_sha256) is not str or _LOWERCASE_SHA256.fullmatch(expected_sha256) is None:
        raise spec.error_type(f"{spec.digest_label} must be a lowercase SHA-256")
    if len(payload) != expected_byte_count:
        raise spec.error_type(f"{spec.role} byte count mismatch")
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise spec.error_type(f"{spec.role} SHA-256 mismatch")
    if spec.reject_bom and payload.startswith(b"\xef\xbb\xbf"):
        raise spec.error_type(f"{bom_role} must not have a UTF-8 BOM")


def reject_duplicate_json_keys(
    pairs: list[tuple[str, object]],
    *,
    message_prefix: str,
    error_factory: Callable[[str], Exception] = CanonicalReferenceError,
) -> dict[str, object]:
    """Construct one dict from json.loads pairs while refusing any repeated key."""

    document: dict[str, object] = {}
    for name, value in pairs:
        if name in document:
            raise error_factory(f"{message_prefix}: {name}")
        document[name] = value
    return document


def require_closed_fields(
    value: object, data_type: type[_DataclassType], role: str
) -> dict[str, object]:
    """Require a plain dict whose keys match the exact dataclass field set."""

    expected = frozenset(field.name for field in fields(data_type))
    if type(value) is not dict or frozenset(value) != expected:
        raise CanonicalReferenceError(f"{role} fields are incomplete or unknown")
    return cast(dict[str, object], value)


def require_array(value: object, role: str) -> list[object]:
    """Require an exact JSON array value (subclasses excluded)."""

    if type(value) is not list:
        raise CanonicalReferenceError(f"{role} must be an array")
    return value


def require_nonempty_string(value: object, role: str) -> str:
    """Require an exact non-empty str value (subclasses excluded)."""

    if type(value) is not str or value == "":
        raise CanonicalReferenceError(f"{role} must be a nonempty string")
    return value


def require_nonnegative_finite(
    value: object, role: str, *, message: str = "must be finite and nonnegative"
) -> float:
    """Require a finite nonnegative JSON number (booleans excluded)."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalReferenceError(f"{role} {message}")
    try:
        checked = float(value)
    except OverflowError as error:
        raise CanonicalReferenceError(f"{role} {message}") from error
    if not math.isfinite(checked) or checked < 0.0:
        raise CanonicalReferenceError(f"{role} {message}")
    return checked


__all__ = (
    "CanonicalPayloadAuthSpec",
    "authenticate_canonical_payload",
    "reject_duplicate_json_keys",
    "require_array",
    "require_closed_fields",
    "require_nonempty_string",
    "require_nonnegative_finite",
)
