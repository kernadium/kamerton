"""Checksum-named sidecar custody for engine-owned capability observations."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

PAYLOAD_SUBDIRECTORY: Final = "payloads"


@dataclass(frozen=True, slots=True)
class CapturedCapabilityEvidence:
    """Canonical capability JSON paired with its checksum-addressed sidecar payloads."""

    document_bytes: bytes
    payloads: Mapping[str, bytes]


class CapabilityPayloadCollector:
    """Collect distinct immutable payloads under checksum-derived relative paths."""

    __slots__ = ("_payloads",)

    def __init__(self) -> None:
        self._payloads: dict[str, bytes] = {}

    def retain(self, payload: bytes) -> str:
        """Stage one nonempty payload and return its checksum-named relative path."""
        if type(payload) is not bytes or not payload:
            raise ValueError("capability payload must be nonempty exact bytes")
        digest = hashlib.sha256(payload).hexdigest()
        relative_path = f"{PAYLOAD_SUBDIRECTORY}/{digest}"
        existing = self._payloads.get(relative_path)
        if existing is not None:
            if existing != payload:
                raise ValueError("distinct capability payloads collided on one sha256")
            return relative_path
        self._payloads[relative_path] = payload
        return relative_path

    def snapshot(self) -> Mapping[str, bytes]:
        """Return an immutable snapshot of all retained checksum-named payloads."""
        return MappingProxyType(dict(self._payloads))


def require_payload_reference(relative_path: str, payload: bytes) -> str:
    """Validate that a sidecar path matches payloads/<sha256(payload)> exactly."""
    if type(payload) is not bytes or not payload:
        raise ValueError("capability payload must be nonempty exact bytes")
    digest = hashlib.sha256(payload).hexdigest()
    expected = f"{PAYLOAD_SUBDIRECTORY}/{digest}"
    if type(relative_path) is not str or relative_path != expected:
        raise ValueError("capability payload path disagrees with its sha256 digest")
    return digest


def _collect_payload_references(value: object, found: dict[str, tuple[str, str]]) -> None:
    if isinstance(value, list):
        for item in value:
            _collect_payload_references(item, found)
        return
    if not isinstance(value, dict):
        return
    path = value.get("path")
    if isinstance(path, str) and path.startswith(f"{PAYLOAD_SUBDIRECTORY}/"):
        digest = value.get("sha256")
        byte_count = value.get("byte_count")
        if type(digest) is not str or type(byte_count) is not str:
            raise ValueError("capability JSON payload metadata disagrees with staged payload")
        recorded = (digest, byte_count)
        existing = found.get(path)
        if existing is not None and existing != recorded:
            raise ValueError("capability JSON payload metadata disagrees with staged payload")
        found[path] = recorded
        return
    for nested in value.values():
        _collect_payload_references(nested, found)


def require_matching_capability_payloads(
    document_bytes: bytes, payloads: Mapping[str, bytes]
) -> None:
    """Verify every staged payload is valid and matches the JSON's reference set exactly."""
    digests = {
        relative_path: require_payload_reference(relative_path, payload_bytes)
        for relative_path, payload_bytes in payloads.items()
    }
    referenced: dict[str, tuple[str, str]] = {}
    _collect_payload_references(json.loads(document_bytes), referenced)
    if set(referenced) != set(digests):
        raise ValueError("capability JSON payload references disagree with staged payloads")
    for relative_path, (digest, byte_count) in referenced.items():
        if digest != digests[relative_path] or byte_count != str(len(payloads[relative_path])):
            raise ValueError("capability JSON payload metadata disagrees with staged payload")
