"""Non-contract diagnostic rendering and file inventory for the smoke child."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .envelope import JsonObject, JsonValue, LoadedEnvelope, SmokeFailure
from .process import CapturedStream, ProcessResult, controlled_environment
from .retained_streams import (
    RULE_DIAGNOSTIC_FIELDS,
    RULE_OUTPUT_IDENTITY,
    RetainedStreamReference,
    RetainedStreams,
)

RULE_DIAGNOSTIC_PUBLISHABLE = "SMOKE_DIAGNOSTIC_PUBLISHABLE"
RULE_INVOCATION_IDENTITY = "SMOKE_INVOCATION_IDENTITY"
RULE_ENVIRONMENT_IDENTITY = "SMOKE_ENVIRONMENT_IDENTITY"

DIAGNOSTIC_RULE_IDS = frozenset(
    {
        RULE_DIAGNOSTIC_FIELDS,
        RULE_DIAGNOSTIC_PUBLISHABLE,
        RULE_INVOCATION_IDENTITY,
        RULE_ENVIRONMENT_IDENTITY,
        RULE_OUTPUT_IDENTITY,
    }
)

type JsonMapping = dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class ObservedFile:
    """One observed regular file in the isolated run directory."""

    path: str
    byte_count: int
    sha256: str


def canonical_json_bytes(value: JsonValue) -> bytes:
    """Produce deterministic local diagnostic bytes without claiming a wire contract."""

    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_json(value: JsonValue) -> str:
    """Hash one deterministic local diagnostic value."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def collect_observed_files(
    working_directory: Path,
) -> tuple[tuple[ObservedFile, ...], tuple[str, ...]]:
    """Inventory regular leaves without following symlinks or special files."""

    records: list[ObservedFile] = []
    issues: list[str] = []
    for path in sorted(working_directory.rglob("*")):
        relative = path.relative_to(working_directory).as_posix()
        if path.is_symlink():
            issues.append(f"symlink:{relative}")
            continue
        if path.is_dir():
            continue
        if not path.is_file():
            issues.append(f"non_regular:{relative}")
            continue
        try:
            content = path.read_bytes()
        except OSError:
            issues.append(f"unreadable:{relative}")
            continue
        records.append(ObservedFile(relative, len(content), hashlib.sha256(content).hexdigest()))
    return tuple(records), tuple(issues)


def build_diagnostic_document(
    loaded: LoadedEnvelope,
    process: ProcessResult,
    files: tuple[ObservedFile, ...],
    inventory_issues: tuple[str, ...],
    retained_streams: RetainedStreams,
) -> JsonObject:
    """Render a complete, explicitly nonpublishable diagnostic object."""

    environment: JsonMapping = dict(sorted(controlled_environment(loaded.envelope.argv).items()))
    argv: list[JsonValue] = list(loaded.envelope.argv)
    file_documents: list[JsonValue] = [
        {"path": record.path, "byte_count": record.byte_count, "sha256": record.sha256}
        for record in files
    ]
    return {
        "publishable": False,
        "envelope": {"byte_count": loaded.byte_count, "sha256": loaded.sha256},
        "invocation": {
            "argv": argv,
            "argv_sha256": sha256_json(argv),
            "environment": environment,
            "environment_sha256": sha256_json(environment),
            "working_directory": loaded.envelope.working_directory,
        },
        "process": {
            "process_id": process.process_id,
            "exit_code": process.exit_code,
            "launch_error": process.launch_error,
            "timed_out": process.timed_out,
            "termination_stage": process.termination_stage.value,
            "monotonic_duration_nanoseconds": process.monotonic_duration_nanoseconds,
            "output_complete": process.output_complete,
            "stdout": _stream_document(process.stdout, retained_streams.stdout),
            "stderr": _stream_document(process.stderr, retained_streams.stderr),
        },
        "files": file_documents,
        "inventory_issues": list(inventory_issues),
    }


def diagnostic_bytes(document: JsonObject) -> bytes:
    """Serialize a diagnostic with one display newline."""

    return canonical_json_bytes(document) + b"\n"


def write_diagnostic(path: Path, document: JsonObject) -> None:
    """Write directly; the smoke tool intentionally defines no artifact transaction semantics."""

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(diagnostic_bytes(document))
    except OSError as caught_error:
        raise SmokeFailure(
            RULE_DIAGNOSTIC_FIELDS,
            f"cannot write smoke diagnostic: {path}",
        ) from caught_error


def _stream_document(
    stream: CapturedStream,
    reference: RetainedStreamReference,
) -> JsonObject:
    return {
        "retained_path": reference.relative_path,
        "retained_sha256": reference.sha256,
        "decoded_text": stream.retained.decode("utf-8", errors="replace"),
        "retained_byte_count": len(stream.retained),
        "total_byte_count": stream.total_byte_count,
        "sha256": stream.sha256,
        "truncated": stream.truncated,
    }


__all__ = [
    "DIAGNOSTIC_RULE_IDS",
    "RULE_DIAGNOSTIC_FIELDS",
    "RULE_DIAGNOSTIC_PUBLISHABLE",
    "RULE_ENVIRONMENT_IDENTITY",
    "RULE_INVOCATION_IDENTITY",
    "RULE_OUTPUT_IDENTITY",
    "ObservedFile",
    "build_diagnostic_document",
    "canonical_json_bytes",
    "collect_observed_files",
    "diagnostic_bytes",
    "sha256_json",
    "write_diagnostic",
]
