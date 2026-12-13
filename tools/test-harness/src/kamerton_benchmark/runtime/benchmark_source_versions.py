"""Benchmark-owned consumed semantic version decoding and projection."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import cast

from ..jsonio import BenchmarkError, JsonObject, canonical_json_bytes, parse_json_bytes

_OPAQUE_DIGEST = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z", flags=re.ASCII | re.IGNORECASE)
_VERSION_GROUPS = ("spec_versions", "file_format_versions", "protocol_versions")


def _is_semantic_token(value: object) -> bool:
    return isinstance(value, str) and bool(value) and all("!" <= ch <= "~" for ch in value)


def _decode_version_resource(payload: bytes) -> dict[str, dict[str, str]]:
    try:
        parsed = parse_json_bytes(payload, "consumed version resource")
    except BenchmarkError as error:
        raise ValueError(str(error)) from error
    if canonical_json_bytes(parsed) != payload:
        raise ValueError("version resource JSON is not canonical")
    if set(parsed) != set(_VERSION_GROUPS):
        raise ValueError("version resource categories differ from contract")
    validated: dict[str, dict[str, str]] = {}
    for category in _VERSION_GROUPS:
        raw_group = parsed[category]
        if not isinstance(raw_group, dict):
            raise ValueError("version resource category is not an object")
        group: dict[str, str] = {}
        for name, token in raw_group.items():
            if (
                not _is_semantic_token(name)
                or not _is_semantic_token(token)
                or cast(str, token).isdecimal()
                or _OPAQUE_DIGEST.fullmatch(cast(str, token)) is not None
            ):
                raise ValueError("version resource must carry semantic tokens")
            group[name] = cast(str, token)
        validated[category] = group
    return validated


def _validate_version_selector(raw_keys: object) -> dict[str, list[str]]:
    if not isinstance(raw_keys, dict) or set(raw_keys) != set(_VERSION_GROUPS):
        raise ValueError("version_keys must declare the exact three version categories")
    selected: dict[str, list[str]] = {}
    for category in _VERSION_GROUPS:
        names = raw_keys[category]
        if not isinstance(names, list) or any(not _is_semantic_token(item) for item in names):
            raise ValueError("version_keys entries must be semantic identifier lists")
        typed_names = [cast(str, item) for item in names]
        if typed_names != sorted(set(typed_names)):
            raise ValueError("version_keys entries must be sorted and unique")
        selected[category] = typed_names
    return selected


def project_versions_from_payload(payload: bytes, declaration: Mapping[str, object]) -> JsonObject:
    """Decode canonical version resource bytes and project declared semantic tokens."""
    resource = _decode_version_resource(payload)
    selector = _validate_version_selector(declaration.get("version_keys"))
    for category, names in selector.items():
        if not set(names).issubset(resource[category]):
            raise ValueError("version_keys references an unknown version token")
    return {
        category: {name: resource[category][name] for name in selector[category]}
        for category in _VERSION_GROUPS
    }


__all__ = ["project_versions_from_payload"]
