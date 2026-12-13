"""Strict manifest wire authentication owned by the artifact-identity facade.

Internal source-budget split only: exact saved validators and refusal order,
with no numerical imports, model evaluation, artifact generation or parser framework.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from typing import Any, Final, cast

import rfc8785

from ...errors import CanonicalReferenceError

_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_.-]*\Z", flags=re.ASCII)
_CONTRACT = re.compile(
    r"kamerton:[a-z][a-z0-9_]*:(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\Z",
    flags=re.ASCII,
)


def _require_identifier(value: object, role: str) -> str:
    if type(value) is not str or _IDENTIFIER.fullmatch(value) is None:
        raise CanonicalReferenceError(f"{role} must be a canonical ASCII identifier")
    return value


def _require_contract(value: object, role: str) -> str:
    if type(value) is not str or _CONTRACT.fullmatch(value) is None:
        raise CanonicalReferenceError(f"{role} must be a complete kamerton contract identity")
    return value


def _require_sorted_unique(values: tuple[str, ...], role: str) -> None:
    if values != tuple(sorted(set(values), key=lambda item: item.encode("utf-8"))):
        raise CanonicalReferenceError(f"{role} must be bytewise sorted and unique")


def require_sha256(value: object, role: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise CanonicalReferenceError(f"{role} must be lowercase SHA-256")
    return value


def _require_digest_tuple(value: tuple[str, ...], role: str, digest_role: str) -> None:
    if type(value) is not tuple:
        raise CanonicalReferenceError(f"{role} must be a tuple")
    for digest in value:
        require_sha256(digest, digest_role)
    _require_sorted_unique(value, role)


def closed_identity_document(value: object, fields: frozenset[str], role: str) -> dict[str, object]:
    if type(value) is not dict or frozenset(value) != fields:
        raise CanonicalReferenceError(f"{role} fields are incomplete or unknown")
    return cast(dict[str, object], value)


def identity_string_tuple(value: object, role: str) -> tuple[str, ...]:
    if type(value) is not list or any(type(item) is not str for item in value):
        raise CanonicalReferenceError(f"{role} must be an array of strings")
    return tuple(cast(list[str], value))


_CASE_FIELDS: Final = frozenset(
    {
        "artifact_set_kind",
        "artifacts",
        "case_id",
        "comparison_sites",
        "contract_id",
        "generation_identity",
        "golden_status",
        "numeric_mode",
        "roster_id",
        "variant_id",
    }
)


def _canonical_bytes(document: object) -> bytes:
    try:
        return rfc8785.dumps(cast(Any, document))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError("manifest cannot be represented as RFC 8785 JSON") from error


def _strict_json_document(payload: bytes) -> dict[str, object]:
    def reject_duplicate(pairs: list[tuple[str, object]]) -> dict[str, object]:
        document: dict[str, object] = {}
        for key, value in pairs:
            if key in document:
                raise CanonicalReferenceError("manifest contains a duplicate object key")
            document[key] = value
        return document

    def reject_constant(_: str) -> None:
        raise CanonicalReferenceError("manifest contains a non-finite JSON token")

    try:
        decoded = payload.decode("utf-8", errors="strict")
        document = json.loads(
            decoded,
            object_pairs_hook=reject_duplicate,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CanonicalReferenceError("manifest is not strict UTF-8 JSON") from error
    if type(document) is not dict:
        raise CanonicalReferenceError("manifest root must be an object")
    if not hmac.compare_digest(_canonical_bytes(document), payload):
        raise CanonicalReferenceError("manifest bytes are not canonical RFC 8785 JSON")
    return cast(dict[str, object], document)


def _authenticated_document(
    payload: bytes, *, expected_byte_count: int, expected_sha256: str
) -> dict[str, object]:
    if type(payload) is not bytes:
        raise CanonicalReferenceError("manifest payload must be exact bytes")
    if isinstance(expected_byte_count, bool) or not isinstance(expected_byte_count, int):
        raise CanonicalReferenceError("expected manifest byte count must be an integer")
    checked_sha256 = require_sha256(expected_sha256, "expected manifest")
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if len(payload) != expected_byte_count or not hmac.compare_digest(
        observed_sha256, checked_sha256
    ):
        raise CanonicalReferenceError("manifest external byte identity mismatched")
    if payload.startswith(b"\xef\xbb\xbf"):
        raise CanonicalReferenceError("manifest must not contain a UTF-8 BOM")
    return _strict_json_document(payload)
