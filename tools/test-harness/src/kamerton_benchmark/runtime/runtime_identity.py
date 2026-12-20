"""Shared actual launch-host and source-lock authentication for existing runtime queries."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    descriptor_identity,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..storage.store import FileStore
from .source_binding import capture_source_binding

DEFAULT_RUNTIME_PROBE_TIMEOUT_SECONDS = 90


@dataclass(frozen=True, slots=True)
class RuntimeQuery:
    """Selected executable and closed environment; registered routes use their shipping launcher."""

    root: Path
    interpreter: Path
    engine_id: str
    environment: dict[str, str]
    log_directory: Path | None = None
    execution: JsonObject | None = None
    training_profile: JsonObject | None = None
    storage_owner: FileStore | None = None
    # Existing untimed-probe default; ordinary plan callers supply their own
    # already-admitted invocation bound instead of a separate cold-JIT ceiling.
    timeout_seconds: int = DEFAULT_RUNTIME_PROBE_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        require_integer(self.timeout_seconds, 1, 3600, "runtime probe timeout_seconds")


def source_identity(
    root: Path,
    *,
    engine_id: str,
    git_executable: Path | None = None,
    standalone_cpu: bool = False,
) -> JsonObject:
    """Observe exact owner-declared consumed Git inputs, never an engine/env source echo."""
    return capture_source_binding(
        root, engine_id, git_executable=git_executable, standalone_cpu=standalone_cpu
    )


def capture_launch_host(interpreter: Path) -> JsonObject:
    """Authenticate a real external runtime without calling it an application build output."""
    executable = interpreter.resolve(strict=True)
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        byte_count, digest = descriptor_identity(descriptor)
    finally:
        os.close(descriptor)
    return {"path": str(executable), "byte_count": byte_count, "sha256": digest}


def verify_runtime_locks(root: Path, locks: JsonObject) -> None:
    """Join a producer's nonempty lock closure to actual retained repository bytes."""
    rows = require_array(locks["files"], "runtime lock files")
    if not rows:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime lock closure is absent")
    for value in rows:
        reference = require_object(value, "runtime lock")
        relative = validate_relative_path(require_string(reference["path"], "lock path"), "lock")
        path = root / relative
        if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)) or (
            sha256_bytes(read_regular_file(path)) != reference["sha256"]
        ):
            raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime lock identity differs")
