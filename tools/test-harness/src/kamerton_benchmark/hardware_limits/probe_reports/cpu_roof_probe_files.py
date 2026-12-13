"""Retained executable and shared-library authentication for CPU-roof evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
from typing import cast

from ...jsonio import BenchmarkError, validate_relative_path
from ..errors import ConfigurationError
from ..schemas import JsonObject
from ..semantic_types import ByteCount
from .common import unsigned_64
from .cpu_roof_probe_types import CpuRoofExecutable, CpuRoofFileIdentity

# derived: bounded hashing I/O chunk, not a hardware cache/traffic assumption.
_HASH_CHUNK_BYTES = 1 << 20


def verify_executable_evidence(document: JsonObject, root: Path) -> CpuRoofExecutable:
    """Authenticate immutable producer bytes while retaining their executed-path receipt."""

    executed_relative = canonical_repository_relative_text(
        cast(str, document["executed_repository_relative_path"]),
        "CPU-roof executed path",
    )
    evidence_text, evidence_path = _repository_evidence_path(document, root, "CPU executable")
    byte_count, sha256 = verify_file_bytes(document, evidence_path, "CPU-roof executable evidence")
    return CpuRoofExecutable(
        evidence_path,
        executed_relative,
        evidence_text,
        sha256,
        ByteCount(byte_count),
    )


def verify_retained_file(
    document: JsonObject,
    root: Path,
    label: str,
) -> CpuRoofFileIdentity:
    """Authenticate one CAS blob without dereferencing its mutable loaded origin."""

    loaded_text = cast(str, document["loaded_absolute_path"])
    loaded = PurePosixPath(loaded_text)
    if not loaded.is_absolute() or ".." in loaded.parts or loaded.as_posix() != loaded_text:
        raise ConfigurationError(f"{label} loaded path must be canonical and absolute")
    evidence_text, evidence_path = _repository_evidence_path(document, root, label)
    byte_count, sha256 = verify_file_bytes(document, evidence_path, f"{label} evidence")
    return CpuRoofFileIdentity(
        Path(loaded_text),
        evidence_path,
        evidence_text,
        sha256,
        ByteCount(byte_count),
    )


def _repository_evidence_path(
    document: JsonObject,
    root: Path,
    label: str,
) -> tuple[str, Path]:
    relative_text = canonical_repository_relative_text(
        cast(str, document["evidence_repository_relative_path"]),
        f"{label} evidence path",
    )
    relative = PurePosixPath(relative_text)
    candidate = root.joinpath(*relative.parts)
    resolved = candidate.resolve(strict=True)
    if (
        resolved != candidate.absolute()
        or not resolved.is_relative_to(root)
        or not resolved.is_file()
    ):
        raise ConfigurationError(f"{label} evidence is linked, missing, or outside repository")
    if resolved.name != cast(str, document["sha256"]):
        raise ConfigurationError(f"{label} evidence filename must equal its SHA-256")
    return relative_text, resolved


def canonical_repository_relative_text(value: str, label: str) -> str:
    """One diagnostic error adapter over the existing harness confinement grammar."""
    try:
        return validate_relative_path(value, label)
    except BenchmarkError as error:
        raise ConfigurationError(str(error)) from error


def verify_file_bytes(document: JsonObject, path: Path, label: str) -> tuple[int, str]:
    byte_count = unsigned_64(
        cast(str, document["byte_count"]), f"{label} byte count", positive=True
    )
    if path.stat().st_size != byte_count:
        raise ConfigurationError(f"{label} byte count disagrees with bound bytes")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    sha256 = digest.hexdigest()
    if sha256 != document["sha256"]:
        raise ConfigurationError(f"{label} SHA-256 disagrees with bound bytes")
    return byte_count, sha256


__all__ = [
    "canonical_repository_relative_text",
    "verify_executable_evidence",
    "verify_file_bytes",
    "verify_retained_file",
]
