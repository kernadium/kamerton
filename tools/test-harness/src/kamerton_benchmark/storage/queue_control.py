"""Small CAS queue controls and disposable front-end event projections."""

from __future__ import annotations

import getpass
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from ..jsonio import (
    MAXIMUM_JSON_ARRAY_ITEMS,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)

if TYPE_CHECKING:
    from .store import FileStore

QUEUE_SCHEMA = "kamerton.benchmark-queue-state/v1"
_QUEUE_FIELDS = frozenset({"schema", "queue_id", "revision", "jobs", "requests", "paused"})
_QUEUE_JOB_FIELDS = frozenset(
    {
        "job_id",
        "plan_id",
        "plan_path",
        "plan_sha256",
        "decision_digests",
        "cells",
        "run_mode",
        "added_request_id",
        "removed",
        "cancel_requested",
    }
)
_QUEUE_REQUEST_FIELDS = frozenset(
    {
        "client_request_id",
        "command_sha256",
        "job_id",
        "resulting_revision",
        "actor",
        "requested_at_unix_ms",
    }
)
_QUEUE_CELL_FIELDS = frozenset({"attempt_id", "cell_id", "state", "superseded_attempt_ids"})
_QUEUE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z", flags=re.ASCII)
_ACTOR_LABEL = re.compile(r"[A-Za-z0-9_.-]{1,64}\Z", flags=re.ASCII)


def default_actor() -> str:
    """Return the operating-system username when it satisfies the actor grammar."""

    try:
        candidate = getpass.getuser()
    except Exception:
        candidate = ""
    return candidate if _ACTOR_LABEL.fullmatch(candidate) is not None else "user"


def validate_actor(value: JsonValue) -> str:
    """Validate an audit actor label (1-64 ASCII characters in [A-Za-z0-9_.-])."""

    if not isinstance(value, str) or _ACTOR_LABEL.fullmatch(value) is None:
        raise BenchmarkError(
            "BENCH_ACTOR",
            "actor must contain 1-64 ASCII letters, digits, dots, underscores, or hyphens",
        )
    return value


def queue_identifier(value: JsonValue, description: str) -> str:
    """Validate an identifier admitted by the private queue-state format."""

    text = require_string(value, description)
    if _QUEUE_IDENTIFIER.fullmatch(text) is None:
        raise BenchmarkError("BENCH_IDENTIFIER", f"invalid {description}")
    return text


def find_queue_request(state: JsonObject, request_id: str) -> JsonObject | None:
    for value in require_array(state["requests"], "queue requests"):
        request = require_object(value, "queue request")
        if request["client_request_id"] == request_id:
            return request
    return None


def find_queue_job(state: JsonObject, job_id: str) -> JsonObject | None:
    job = queue_identifier(job_id, "job_id")
    for value in require_array(state["jobs"], "queue jobs"):
        candidate = require_object(value, "queue job")
        if candidate["job_id"] == job:
            return candidate
    return None


def find_queue_cell(state: JsonObject, job_id: str, cell_id: str) -> JsonObject:
    job = find_queue_job(state, job_id)
    if job is not None:
        cell = queue_identifier(cell_id, "cell_id")
        for value in require_array(job["cells"], "queue cells"):
            candidate = require_object(value, "queue cell")
            if candidate["cell_id"] == cell:
                return candidate
    raise BenchmarkError("BENCH_QUEUE_JOB", "queue cell identity is unknown")


def queue_attempt_id(request: JsonObject) -> str:
    return "attempt-" + sha256_bytes(canonical_json_bytes(request))


def require_dispatchable(state: JsonObject, job_id: str) -> None:
    """Keep refusal policy with the existing queue validation/control owner."""
    found = find_queue_job(state, job_id)
    if found is None:
        raise BenchmarkError("BENCH_QUEUE_JOB", "execution request names an unknown job")
    if state["paused"]:
        raise BenchmarkError("BENCH_QUEUE_PAUSED", "NEXT dispatch is paused")
    if found["removed"]:
        raise BenchmarkError("BENCH_QUEUE_REMOVED", "execution job was removed")
    if found["cancel_requested"]:
        raise BenchmarkError("BENCH_QUEUE_CANCELLED", "execution job was cancelled")


def validate_queue(document: JsonObject) -> JsonObject:
    """Validate the complete mutable scheduling authority before it is used."""

    require_exact_fields(document, _QUEUE_FIELDS, "queue state")
    if document["schema"] != QUEUE_SCHEMA:
        raise BenchmarkError("BENCH_QUEUE_SCHEMA", "unsupported queue state")
    if not isinstance(document["paused"], bool):
        raise BenchmarkError("BENCH_QUEUE_SCHEMA", "paused must be boolean")
    queue_identifier(document["queue_id"], "queue_id")
    revision = require_integer(document["revision"], 0, (1 << 63) - 1, "revision")
    jobs = require_array(document["jobs"], "queue jobs")
    job_ids = [_validate_queue_job(value, index) for index, value in enumerate(jobs)]
    if len(job_ids) != len(set(job_ids)):
        raise BenchmarkError("BENCH_QUEUE_JOB", "queue job identity or cells are invalid")
    _validate_queue_requests(document["requests"], revision, set(job_ids))
    return document


def _validate_queue_job(value: JsonValue, index: int) -> str:
    job = require_object(value, f"queue job {index}")
    require_exact_fields(job, _QUEUE_JOB_FIELDS, f"queue job {index}")
    job_id = queue_identifier(job["job_id"], "job_id")
    if not all(isinstance(job[name], bool) for name in ("removed", "cancel_requested")):
        raise BenchmarkError("BENCH_QUEUE_JOB", "job controls must be boolean")
    cells = require_array(job["cells"], "queue cells")
    cell_ids = [_validate_queue_cell(value) for value in cells]
    if job["run_mode"] != "development" or not cell_ids or len(cell_ids) != len(set(cell_ids)):
        raise BenchmarkError("BENCH_QUEUE_JOB", "queue job identity or cells are invalid")
    decisions = require_object(job["decision_digests"], "queue decision digests")
    require_exact_fields(decisions, frozenset({"MEAS-001", "SCEN-001"}), "decisions")
    for name in ("plan_id", "plan_path", "plan_sha256", "added_request_id"):
        require_string(job[name], f"queue job {name}")
    return job_id


def _validate_queue_cell(value: JsonValue) -> str:
    cell = require_object(value, "queue cell")
    require_exact_fields(cell, _QUEUE_CELL_FIELDS, "queue cell")
    cell_id = queue_identifier(cell["cell_id"], "cell_id")
    attempt = cell["attempt_id"]
    history = require_array(cell["superseded_attempt_ids"], "superseded attempts")
    superseded = [queue_identifier(value, "superseded attempt") for value in history]
    if cell["state"] == "running" and isinstance(attempt, str):
        queue_identifier(attempt, "attempt_id")
    elif cell["state"] != "queued" or attempt is not None:
        raise BenchmarkError("BENCH_QUEUE_JOB", "queue cell state is invalid")
    if (
        len(superseded) > MAXIMUM_JSON_ARRAY_ITEMS
        or len(superseded) != len(set(superseded))
        or attempt in superseded
        or (cell["state"] == "queued" and superseded)
    ):
        raise BenchmarkError("BENCH_QUEUE_JOB", "queue cell supersession history is invalid")
    return cell_id


def _validate_queue_requests(value: JsonValue, revision: int, job_ids: set[str]) -> None:
    requests = require_array(value, "queue requests")
    request_ids: set[str] = set()
    previous_revision = 0
    for index, request_value in enumerate(requests):
        request = require_object(request_value, f"queue request {index}")
        require_exact_fields(request, _QUEUE_REQUEST_FIELDS, f"queue request {index}")
        validate_actor(request["actor"])
        require_integer(request["requested_at_unix_ms"], 1, (1 << 53) - 1, "request timestamp")
        request_id = queue_identifier(request["client_request_id"], "client_request_id")
        request_revision = require_integer(request["resulting_revision"], 1, revision, "revision")
        if (
            request_id in request_ids
            or request_revision <= previous_revision
            or request["job_id"] not in job_ids | {"queue"}
        ):
            raise BenchmarkError("BENCH_QUEUE_REQUEST", "request history is invalid")
        require_string(request["command_sha256"], "command_sha256")
        request_ids.add(request_id)
        previous_revision = request_revision


def control_queue(
    store: FileStore,
    operation: str,
    job_id: str | None,
    expected_revision: int,
    client_request_id: str,
) -> JsonObject:
    command: JsonObject = {
        "actor": store.actor,
        "operation": operation,
        "job_id": job_id,
        "client_request_id": client_request_id,
    }
    # Removal waits for neither work nor cleanup: kernel-owned dispatch refuses before CAS.
    # Hold the existing authority through the update, so a new dispatch cannot race a probe.
    authority = store.runner_authority() if operation == "remove" else nullcontext()
    with (
        authority,
        store.queue_request(command, expected_revision, reject_duplicate=False) as values,
    ):
        state, request, changed = values
        if changed:
            request["job_id"] = job_id or "queue"
            if operation in {"pause", "resume"}:
                state["paused"] = operation == "pause"
            else:
                job = find_queue_job(state, job_id or "")
                if job is None:
                    raise BenchmarkError("BENCH_QUEUE_JOB", "control names an unknown job")
                cells = [
                    require_object(value, "cell") for value in require_array(job["cells"], "cells")
                ]
                if operation == "remove":
                    job["removed"] = True
                elif operation == "cancel":
                    if not any(
                        cell["state"] == "running"
                        and not store.attempt_is_terminal(
                            require_string(cell["attempt_id"], "attempt")
                        )
                        for cell in cells
                    ):
                        raise BenchmarkError(
                            "BENCH_QUEUE_RUNNING", "cancel requires a running attempt"
                        )
                    job["cancel_requested"] = True
                    for work in _work_directories(store, job_id or ""):
                        marker = work / "cancel.json"
                        if not marker.exists():
                            store.create_once_json(
                                marker, {"job_id": job_id, "cancel_requested": True}
                            )
                else:
                    raise BenchmarkError("BENCH_ARGUMENTS", "unknown queue control")
    return {
        "kind": "queue_control",
        "operation": operation,
        "job_id": job_id,
        "changed": changed,
        "resulting_revision": request["resulting_revision"],
        "client_request_id": client_request_id,
    }


def require_not_cancelled(store: FileStore, job_id: str) -> None:
    job = find_queue_job(store.load_queue(), job_id)
    if job is None or job["cancel_requested"]:
        raise BenchmarkError("BENCH_CANCELLED", "running attempt was cancelled")


def cancelled_evidence(store: FileStore, job_id: str) -> list[JsonValue]:
    records: list[JsonValue] = []
    for work in _work_directories(store, job_id):
        for path in sorted(work.rglob("*")):
            if path.is_symlink():
                raise BenchmarkError("BENCH_SYMLINK", "cancelled evidence contains a symlink")
            if path.is_file():
                serialized = read_regular_file(path)
                records.append(
                    {
                        "path": path.relative_to(store.root).as_posix(),
                        "byte_count": len(serialized),
                        "sha256": sha256_bytes(serialized),
                    }
                )
    return records


def _work_directories(store: FileStore, job_id: str) -> list[Path]:
    if not store.work_path.exists():
        return []
    paths = [path for path in store.work_path.iterdir() if path.name.startswith(job_id + ".")]
    for path in paths:
        if path.is_symlink() or not path.is_dir():
            raise BenchmarkError("BENCH_SYMLINK", "work evidence directory is invalid")
    return paths


def queue_jobs(state: JsonObject) -> tuple[JsonObject, ...]:
    return tuple(
        dict(require_object(value, "queue job"))
        for value in require_array(state["jobs"], "queue jobs")
    )


@contextmanager
def apply_queue_request(
    store: FileStore,
    command: JsonObject,
    expected_revision: int,
    *,
    reject_duplicate: bool,
) -> Iterator[tuple[JsonObject, JsonObject, bool]]:
    """Apply one audited idempotent CAS command; actor labels are not authentication."""
    actor = validate_actor(command["actor"])
    request_id = queue_identifier(command["client_request_id"], "client_request_id")
    command_sha256 = sha256_bytes(canonical_json_bytes(command))
    with store.scheduling_transaction() as state:
        existing = find_queue_request(state, request_id)
        if existing is not None:
            if existing["command_sha256"] != command_sha256:
                raise BenchmarkError("BENCH_REQUEST_REUSE", "client_request_id was already used")
            if reject_duplicate:
                raise BenchmarkError(
                    "BENCH_ATTEMPT_DUPLICATE",
                    "identical execution request is already recorded",
                )
            yield state, existing, False
            return
        revision = require_integer(state["revision"], 0, (1 << 63) - 1, "revision")
        if revision != expected_revision:
            raise BenchmarkError(
                "BENCH_QUEUE_REVISION",
                f"expected revision {expected_revision}, observed {revision}",
            )
        request: JsonObject = {
            "actor": actor,
            "requested_at_unix_ms": time.time_ns() // 1_000_000,
            "client_request_id": request_id,
            "command_sha256": command_sha256,
            "job_id": None,
            "resulting_revision": revision + 1,
        }
        yield state, request, True
        require_string(request["job_id"], "request job_id")
        state["requests"] = [*require_array(state["requests"], "queue requests"), request]
        state["revision"] = revision + 1
