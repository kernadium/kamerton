"""Minimal content-addressed storage for generated bundle bytes."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, final

from ..protocol.artifact_identity import ArtifactProvenance, ArtifactReference, require_sha256

_OBJECT_PREFIX: Final = PurePosixPath("objects/sha256")


class BundleError(ValueError):
    """Base error for invalid or unsafe generated-bundle operations."""


class BundleCollisionError(BundleError):
    """Raised when create-once storage observes different bytes at one identity."""


class BundleClosureError(BundleError):
    """Raised when persisted files differ from the complete expected bundle image."""


@final
@dataclass(frozen=True, slots=True)
class ContentObjectIdentity:
    """Identity returned after one payload enters the in-memory object set."""

    path: str
    byte_count: int
    sha256: str


def _payload_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _require_payload(value: object) -> bytes:
    if type(value) is not bytes or not value:
        raise BundleError("content object payload must be nonempty immutable bytes")
    return value


def object_path_for_sha256(sha256: str) -> str:
    """Derive the sole canonical path for a SHA-256-addressed object."""

    digest = require_sha256(sha256, "content object")
    return str(_OBJECT_PREFIX / digest[:2] / digest)


def _normalize_expected(
    expected_files: Mapping[str, bytes], manifest_alias: str | None = None
) -> dict[str, bytes]:
    if not isinstance(expected_files, Mapping) or not expected_files:
        raise BundleError("expected bundle image must be a nonempty mapping")
    normalized: dict[str, bytes] = {}
    for path, candidate_payload in expected_files.items():
        if type(path) is not str:
            raise BundleError("bundle path must be a string")
        payload = _require_payload(candidate_payload)
        if manifest_alias is not None and path == "manifest.json":
            continue
        digest = _payload_sha256(payload)
        expected_path = object_path_for_sha256(digest)
        if path != expected_path:
            raise BundleCollisionError(
                f"content object path/hash mismatch: expected {expected_path}, received {path}"
            )
        normalized[path] = payload
    if manifest_alias is not None:
        alias_payload = expected_files.get("manifest.json")
        if (
            type(manifest_alias) is not str
            or manifest_alias not in normalized
            or normalized[manifest_alias] != alias_payload
        ):
            raise BundleCollisionError("manifest.json alias must equal its declared CAS object")
        normalized["manifest.json"] = normalized[manifest_alias]
    return {
        path: normalized[path]
        for path in sorted(normalized, key=lambda value: value.encode("utf-8"))
    }


def _require_safe_root(root: Path) -> None:
    if root.is_symlink():
        raise BundleCollisionError("bundle root must not be a symbolic link")
    if root.exists() and not root.is_dir():
        raise BundleCollisionError("bundle root must be a directory")


def _read_actual_files(root: Path) -> dict[str, bytes]:
    _require_safe_root(root)
    if not root.exists():
        return {}
    actual: dict[str, bytes] = {}
    for candidate in sorted(root.rglob("*"), key=lambda value: value.as_posix().encode("utf-8")):
        relative_path = candidate.relative_to(root).as_posix()
        if candidate.is_symlink():
            raise BundleClosureError(f"bundle contains unsafe symbolic link: {relative_path}")
        if candidate.is_dir():
            continue
        if not candidate.is_file():
            raise BundleClosureError(f"bundle contains non-regular entry: {relative_path}")
        actual[relative_path] = candidate.read_bytes()
    return actual


def _closure_differences(
    expected: Mapping[str, bytes], actual: Mapping[str, bytes]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    expected_paths = set(expected)
    actual_paths = set(actual)
    missing = tuple(sorted(expected_paths - actual_paths, key=lambda value: value.encode("utf-8")))
    changed = tuple(
        sorted(
            (path for path in expected_paths & actual_paths if expected[path] != actual[path]),
            key=lambda value: value.encode("utf-8"),
        )
    )
    extra = tuple(sorted(actual_paths - expected_paths, key=lambda value: value.encode("utf-8")))
    return missing, changed, extra


def _format_closure_error(
    missing: tuple[str, ...], changed: tuple[str, ...], extra: tuple[str, ...]
) -> str:
    differences: list[str] = []
    if missing:
        differences.append(f"missing={list(missing)!r}")
    if changed:
        differences.append(f"changed={list(changed)!r}")
    if extra:
        differences.append(f"extra={list(extra)!r}")
    return "bundle closure mismatch: " + "; ".join(differences)


def check_bundle(
    root: Path, expected_files: Mapping[str, bytes], *, manifest_alias: str | None = None
) -> None:
    """Check exact closure; an explicit manifest alias must equal its in-image CAS target."""

    expected = _normalize_expected(expected_files, manifest_alias)
    actual = _read_actual_files(root)
    missing, changed, extra = _closure_differences(expected, actual)
    if missing or changed or extra:
        raise BundleClosureError(_format_closure_error(missing, changed, extra))


def _ensure_parent_directories(root: Path, relative_parent: PurePosixPath) -> None:
    current = root
    for part in relative_parent.parts:
        current /= part
        if current.is_symlink():
            raise BundleCollisionError(
                f"bundle destination parent must not be a symbolic link: {current}"
            )
        if current.exists() and not current.is_dir():
            raise BundleCollisionError(f"bundle destination parent is not a directory: {current}")
        current.mkdir(exist_ok=True)


def _write_create_once(destination: Path, payload: bytes) -> None:
    try:
        with destination.open("xb") as destination_stream:
            destination_stream.write(payload)
            destination_stream.flush()
            os.fsync(destination_stream.fileno())
    except FileExistsError:
        if destination.is_symlink() or not destination.is_file():
            raise BundleCollisionError(
                f"create-once destination is not a regular file: {destination}"
            ) from None
        if destination.read_bytes() != payload:
            raise BundleCollisionError(
                f"create-once destination contains different bytes: {destination}"
            ) from None


def publish_bundle(
    root: Path, expected_files: Mapping[str, bytes], *, manifest_alias: str | None = None
) -> None:
    """Publish create-once objects and an optional CAS-identical ``manifest.json`` alias."""

    expected = _normalize_expected(expected_files, manifest_alias)
    _require_safe_root(root)
    actual = _read_actual_files(root)
    missing, changed, extra = _closure_differences(expected, actual)
    if changed:
        raise BundleCollisionError(_format_closure_error((), changed, ()))
    if extra:
        raise BundleClosureError(_format_closure_error((), (), extra))

    root.mkdir(parents=True, exist_ok=True)
    _require_safe_root(root)
    for path in missing:
        relative_path = PurePosixPath(path)
        _ensure_parent_directories(root, relative_path.parent)
        destination = root.joinpath(*relative_path.parts)
        _write_create_once(destination, expected[path])
    check_bundle(root, expected, manifest_alias=manifest_alias)


@final
class ContentAddressedBundle:
    """Accumulate generated bytes without touching disk until explicit publication."""

    def __init__(self) -> None:
        self._payloads: dict[str, bytes] = {}

    def add_object(self, payload: bytes) -> ContentObjectIdentity:
        """Add or deduplicate one immutable payload by its SHA-256 path."""

        checked_payload = _require_payload(payload)
        digest = _payload_sha256(checked_payload)
        path = object_path_for_sha256(digest)
        if path in self._payloads and self._payloads[path] != checked_payload:
            raise BundleCollisionError(f"distinct payloads collided at SHA-256 object path {path}")
        self._payloads[path] = checked_payload
        return ContentObjectIdentity(path=path, byte_count=len(checked_payload), sha256=digest)

    def add_artifact(
        self,
        payload: bytes,
        *,
        role: str,
        contract_id: str,
        media_type: str,
        provenance: ArtifactProvenance,
    ) -> ArtifactReference:
        """Store one payload and describe it through the shared artifact identity."""

        identity = self.add_object(payload)
        return ArtifactReference(
            role=role,
            path=identity.path,
            contract_id=contract_id,
            media_type=media_type,
            byte_count=str(identity.byte_count),
            sha256=identity.sha256,
            provenance=provenance,
        )

    def snapshot(self) -> dict[str, bytes]:
        """Return an isolated, byte-stable mapping suitable for scratch replay."""

        return {
            path: self._payloads[path]
            for path in sorted(self._payloads, key=lambda value: value.encode("utf-8"))
        }

    def publish(self, root: Path) -> None:
        """Publish this in-memory image with create-once semantics."""

        publish_bundle(root, self.snapshot())

    def check(self, root: Path) -> None:
        """Check this in-memory image against an exact on-disk closure."""

        check_bundle(root, self.snapshot())
