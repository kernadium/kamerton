"""Digest-named answer file storage and lookup helpers for stored reference answers."""

from __future__ import annotations

import shutil
from pathlib import Path

from ...jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_object,
    require_sha256,
)
from ...storage.artifacts import file_record

CROSS_CHECK_PRODUCER = "kamerton_canonical.engine.initialize_parameters"
_CROSS_CHECK_FIELDS = frozenset({"status", "producer", "elapsed_ns", "byte_count", "sha256"})


def matched_cross_check(byte_count: int, sha256: str, elapsed_ns: int) -> JsonObject:
    """Matched PRNG-001 initialization cross-check record bound to the compared weights digest."""
    return {
        "status": "matched",
        "producer": CROSS_CHECK_PRODUCER,
        "elapsed_ns": elapsed_ns,
        "byte_count": byte_count,
        "sha256": sha256,
    }


def _compare_cross_check_weights(
    byte_count: int, checked_sha: str, expected_weights: JsonValue
) -> str | None:
    if not isinstance(expected_weights, dict):
        return "identity.weights must be an object to verify initialization_cross_check"
    expected_bytes = expected_weights.get("byte_count")
    expected_sha = expected_weights.get("sha256")
    if isinstance(expected_bytes, bool) or byte_count != expected_bytes:
        return (
            f"initialization_cross_check.byte_count {byte_count} differs from "
            f"identity.weights.byte_count {expected_bytes!r}"
        )
    if checked_sha != expected_sha:
        return (
            f"initialization_cross_check.sha256 {checked_sha!r} differs from "
            f"identity.weights.sha256 {expected_sha!r}"
        )
    return None


def _cross_check_digest_defect(cross_check: JsonObject, expected_weights: JsonValue) -> str | None:
    byte_count = cross_check.get("byte_count")
    digest = cross_check.get("sha256")
    if byte_count is None or digest is None:
        return "initialization_cross_check is missing compared weights byte_count or sha256"
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
        return f"initialization_cross_check.byte_count {byte_count!r} must be a positive integer"
    try:
        checked_sha = require_sha256(
            digest, "initialization_cross_check.sha256", error_code="BENCH_REFERENCE_ANSWER"
        )
    except BenchmarkError as error:
        return str(error)
    return _compare_cross_check_weights(byte_count, checked_sha, expected_weights)


def cross_check_defect(document: JsonObject, identity: JsonObject) -> str | None:
    """Reason initialization_cross_check does not bind identity.weights, or None when valid."""
    cross_check = document.get("initialization_cross_check")
    if cross_check is None:
        return (
            "initialization_cross_check is missing or null; stored answers must "
            "cross-check cached weights against canonical PRNG-001 initialization"
        )
    if not isinstance(cross_check, dict):
        return f"initialization_cross_check {cross_check!r} must be an object with status 'matched'"
    status = cross_check.get("status")
    if status != "matched":
        return f"initialization_cross_check.status {status!r} differs from 'matched'"
    return _cross_check_digest_defect(
        cross_check, identity.get("weights")
    ) or _cross_check_metadata_defect(cross_check)


def _cross_check_metadata_defect(cross_check: JsonObject) -> str | None:
    if frozenset(cross_check) != _CROSS_CHECK_FIELDS:
        return (
            "initialization_cross_check must carry exact fields "
            "status, producer, elapsed_ns, byte_count, sha256"
        )
    producer = cross_check["producer"]
    if producer != CROSS_CHECK_PRODUCER:
        return (
            f"initialization_cross_check.producer {producer!r} "
            f"differs from {CROSS_CHECK_PRODUCER!r}"
        )
    elapsed_ns = cross_check["elapsed_ns"]
    if isinstance(elapsed_ns, bool) or not isinstance(elapsed_ns, int) or elapsed_ns < 0:
        return f"initialization_cross_check.elapsed_ns {elapsed_ns!r} must be a nonnegative integer"
    return None


def envelope_cross_check(
    document: JsonObject | None, *, cross_check: bool, fresh: JsonObject | None
) -> JsonValue:
    """Return the fresh comparison or the requested, already-validated reuse record."""
    if fresh is not None:
        return fresh
    return (
        document.get("initialization_cross_check") if document is not None and cross_check else None
    )


def require_reusable_cross_check(
    answer_path: str, document: JsonObject, identity: JsonObject, *, cross_check: bool
) -> None:
    """Refuse reusing a stored answer that lacks a requested weights cross-check."""
    if not cross_check:
        return
    defect = cross_check_defect(document, identity)
    if defect is not None:
        folder = Path(answer_path).parent.as_posix()
        raise BenchmarkError(
            "BENCH_REFERENCE_ANSWER",
            f"existing stored answer {folder} cannot satisfy --cross-check-initialization "
            f"({defect}); delete {folder} and re-run with --cross-check-initialization",
        )


def write_answer_folder(
    root: Path,
    folder: Path,
    answer_file_name: str,
    document: JsonObject,
    files: dict[str, bytes],
) -> None:
    """Write every binary payload once, then answer.json last as the completion marker."""
    (root / folder.parent).mkdir(parents=True, exist_ok=True)
    try:
        (root / folder).mkdir()
    except FileExistsError as error:
        raise BenchmarkError(
            "BENCH_REFERENCE_ANSWER",
            f"{folder} exists without {answer_file_name}; remove it first",
        ) from error
    try:
        for name, payload in files.items():
            _create_once(root / folder / name, payload)
        # Written last: its presence marks a complete answer.
        _create_once(root / folder / answer_file_name, canonical_json_bytes(document))
    except BaseException:
        # Only this call's own incomplete files are removed, so a corrected retry can proceed.
        shutil.rmtree(root / folder)
        raise


def _create_once(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)


def find_answers_for_other_weights(
    root: Path,
    directories: tuple[Path, ...],
    answer_file_name: str,
    identity: JsonObject,
) -> list[JsonObject]:
    """Stored answers for the same network, input and reference, made from other weights."""
    wanted = {key: value for key, value in identity.items() if key != "weights"}
    found: list[JsonObject] = []
    seen: set[str] = set()
    for directory in directories:
        for path in sorted(directory.glob(f"*/{answer_file_name}")):
            if path.parent.name not in seen:
                seen.add(path.parent.name)
                document = load_json(path, "reference answer", canonical=True)
                other = require_object(document["identity"], "answer identity")
                if {key: value for key, value in other.items() if key != "weights"} == wanted:
                    found.append({"answer": file_record(root, path), "weights": other["weights"]})
    return found


__all__ = [
    "CROSS_CHECK_PRODUCER",
    "cross_check_defect",
    "envelope_cross_check",
    "find_answers_for_other_weights",
    "matched_cross_check",
    "require_reusable_cross_check",
    "write_answer_folder",
]
