"""Composition boundary for one smoke execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .diagnostic import (
    ObservedFile,
    build_diagnostic_document,
    collect_observed_files,
    write_diagnostic,
)
from .envelope import LoadedEnvelope, load_envelope, resolve_working_directory
from .process import ProcessResult, run_direct_child
from .retained_streams import write_retained_streams


@dataclass(frozen=True, slots=True)
class SmokeRun:
    """Inputs and observed results retained by one direct-child run."""

    loaded_envelope: LoadedEnvelope
    process: ProcessResult
    files: tuple[ObservedFile, ...]
    inventory_issues: tuple[str, ...]
    diagnostic_path: Path


def run_smoke(repository_root: Path, envelope_path: Path, diagnostic_path: Path) -> SmokeRun:
    """Execute one envelope and always retain its process diagnostic."""

    loaded = load_envelope(envelope_path)
    working_directory = resolve_working_directory(
        repository_root,
        loaded.envelope.working_directory,
    )
    process = run_direct_child(
        loaded.envelope.argv,
        working_directory,
        loaded.envelope.timeout_milliseconds,
        loaded.envelope.maximum_output_bytes,
    )
    files, issues = collect_observed_files(working_directory)
    retained_streams = write_retained_streams(diagnostic_path.parent, process)
    document = build_diagnostic_document(loaded, process, files, issues, retained_streams)
    write_diagnostic(diagnostic_path, document)
    return SmokeRun(loaded, process, files, issues, diagnostic_path)


__all__ = ["SmokeRun", "run_smoke"]
