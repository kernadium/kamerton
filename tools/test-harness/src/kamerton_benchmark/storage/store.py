"""Durable files-only queue and create-once state anchored to one Linux dirfd."""

from __future__ import annotations

import errno
import os
import secrets
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, suppress
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    exists_at,
    load_json,
    open_authenticated_directory,
    open_directory_at,
    open_parent_at,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..models import (
    QUEUE_SCHEMA,
    BenchmarkPlan,
    find_queue_cell,
    find_queue_job,
    queue_attempt_id,
    queue_identifier,
    validate_queue,
)
from .queue_authority import claim_descriptor
from .queue_control import (
    apply_queue_request,
    default_actor,
    queue_jobs,
    require_dispatchable,
    validate_actor,
)
from .store_io import (
    OwnedFileWriter,
    anchored_relative,
    directory_identity,
    locked_file,
    relative_parts,
    replace_queue,
)

ATTEMPT_SCHEMA = "kamerton.benchmark-attempt/v1"


class FileStore(OwnedFileWriter):
    root: Path

    def __init__(
        self, root: Path, *, actor: str | None = None, _parent: FileStore | None = None
    ) -> None:
        self.actor = validate_actor(default_actor() if actor is None else actor)
        if _parent is None:
            self._declared_root = root.absolute()
            self._root_fd = open_authenticated_directory(self._declared_root)
        else:
            parts = anchored_relative(_parent.root, root)
            self._declared_root = _parent._declared_root.joinpath(*parts)
            self._root_fd = open_directory_at(_parent._root_fd, parts, create=True)
        self.directory_identity = directory_identity(self._declared_root, self._root_fd)
        self.root = Path(f"/proc/self/fd/{self._root_fd}")
        self.queue_path = self.root / "queue-state.json"
        self.attempts_path = self.root / "attempts"
        self.results_path = self.root / "results"
        self.work_path = self.root / "work"

    def close(self) -> None:
        descriptor = getattr(self, "_root_fd", -1)
        if descriptor >= 0:
            os.close(descriptor)
            self._root_fd = -1

    def __del__(self) -> None:
        with suppress(OSError):
            self.close()

    def load_queue(self) -> JsonObject:
        try:
            state = load_json(self.queue_path, "queue state", canonical=True)
        except BenchmarkError as caught_error:
            if caught_error.code == "BENCH_FILE_READ" and not exists_at(
                self._root_fd, "queue-state.json"
            ):
                return _empty_queue(self.directory_identity)
            raise
        return validate_queue(state)

    def add_job(
        self,
        plan: BenchmarkPlan,
        *,
        expected_revision: int,
        client_request_id: str,
    ) -> tuple[JsonObject, bool]:
        command: JsonObject = {
            "actor": self.actor,
            "client_request_id": client_request_id,
            "operation": "queue.add",
            "plan_path": plan.source_path,
            "plan_sha256": plan.source_sha256,
            "run_mode": plan.run_mode,
        }
        with self.queue_request(command, expected_revision, reject_duplicate=False) as values:
            state, request, changed = values
            if not changed:
                return dict(request), False
            resulting_revision = require_integer(
                request["resulting_revision"], 1, (1 << 63) - 1, "revision"
            )
            job_id = (
                "job-"
                + sha256_bytes(
                    canonical_json_bytes(
                        {
                            "command_sha256": request["command_sha256"],
                            "queue_id": state["queue_id"],
                            "revision": resulting_revision,
                        }
                    )
                )[:24]
            )
            job: JsonObject = {
                "added_request_id": request["client_request_id"],
                "removed": False,
                "cancel_requested": False,
                "cells": [
                    {
                        "attempt_id": None,
                        "cell_id": cell.cell_id,
                        "state": "queued",
                        "superseded_attempt_ids": [],
                    }
                    for cell in plan.cells
                ],
                "decision_digests": plan.decision_digests,
                "job_id": job_id,
                "plan_id": plan.plan_id,
                "plan_path": plan.source_path,
                "plan_sha256": plan.source_sha256,
                "run_mode": plan.run_mode,
            }
            request["job_id"] = job_id
            state["jobs"] = [*require_array(state["jobs"], "queue jobs"), job]
            return request, True

    def begin_attempt(
        self,
        job_id: str,
        *,
        expected_revision: int,
        client_request_id: str,
        retry_abandoned: bool,
    ) -> str:
        job = queue_identifier(job_id, "job_id")
        command: JsonObject = {
            "actor": self.actor,
            "client_request_id": client_request_id,
            "job_id": job,
            "operation": "run",
            "retry_abandoned": retry_abandoned,
        }
        with self.queue_request(command, expected_revision, reject_duplicate=True) as values:
            state, request, _changed = values
            require_dispatchable(state, job)
            request["job_id"] = job
            return queue_attempt_id(request)

    def claim_cell(
        self,
        job_id: str,
        cell_id: str,
        attempt_id: str,
        *,
        retry_abandoned: bool,
        abandoned: Callable[[str], bool],
    ) -> str | None:
        attempt = queue_identifier(attempt_id, "attempt_id")
        with locked_file(self._root_fd, ".queue-state.lock"):
            state = self.load_queue()
            cell = find_queue_cell(state, job_id, cell_id)
            previous = cell["attempt_id"]
            if cell["state"] == "running" and (
                not retry_abandoned or not isinstance(previous, str) or not abandoned(previous)
            ):
                raise BenchmarkError("BENCH_CELL_RUNNING", "cell already has a running attempt")
            if isinstance(previous, str):
                history = require_array(cell["superseded_attempt_ids"], "superseded attempts")
                cell["superseded_attempt_ids"] = [*history, previous]
            cell.update(attempt_id=attempt, state="running")
            state["revision"] = require_integer(state["revision"], 0, (1 << 63) - 2, "revision") + 1
            validate_queue(state)
            replace_queue(self._root_fd, state)
            return previous if isinstance(previous, str) else None

    def jobs(self) -> tuple[JsonObject, ...]:
        return queue_jobs(self.load_queue())

    def job_statuses(self, state: JsonObject) -> tuple[JsonObject, ...]:
        """Read actual latest outcomes without changing the queue's scheduling intent."""
        latest: dict[str, JsonObject] = {}
        last_attempt: str | None = None
        for value in require_array(state["requests"], "requests"):
            request = require_object(value, "queue request")
            if _is_run_request(request):
                latest[require_string(request["job_id"], "job id")] = request
                last_attempt = queue_attempt_id(request)
        active = last_attempt if last_attempt is not None and self.runner_is_active() else None
        return tuple(
            _job_status(self, job, latest.get(str(job["job_id"])), active)
            for job in queue_jobs(state)
        )

    @contextmanager
    def runner_authority(self) -> Iterator[None]:
        """Refuse a second dispatch before it can mutate queue state."""
        descriptor = os.open(
            ".runner.lock",
            os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
            dir_fd=self._root_fd,
        )
        with claim_descriptor(descriptor, "BENCH_RUNNER_ACTIVE"):
            yield

    def runner_is_active(self) -> bool:
        """Probe kernel ownership, not a namespace-local or recycled PID."""
        try:
            descriptor = os.open(
                ".runner.lock", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=self._root_fd
            )
        except FileNotFoundError:
            return False
        try:
            with claim_descriptor(descriptor, "BENCH_RUNNER_ACTIVE"):
                return False
        except BenchmarkError as caught_error:
            if caught_error.code == "BENCH_RUNNER_ACTIVE":
                return True
            raise

    def create_directory(self, relative: Path) -> Path:
        parts = relative_parts(relative)
        descriptor = open_directory_at(self._root_fd, parts, create=True)
        os.close(descriptor)
        return self.root.joinpath(*parts)

    def child_store(self, path: Path) -> FileStore:
        """Own a nested directory through this store, without reopening its procfs spelling."""
        return FileStore(path, actor=self.actor, _parent=self)

    def create_work_directory(self, job_id: str, cell_id: str) -> Path:
        name = f"{queue_identifier(job_id, 'job_id')}.{queue_identifier(cell_id, 'cell_id')}."
        name += f"{secrets.token_hex(12)}.incomplete"
        return self.create_directory(Path("work") / name)

    def write_attempt(self, attempt_id: str, record: JsonObject) -> None:
        identifier = queue_identifier(attempt_id, "attempt_id")
        _validate_terminal_record(identifier, record)
        with locked_file(self._root_fd, ".queue-state.lock"):
            path = self.attempts_path / f"{identifier}.json"
            self.create_once_json(path, record)
            os.fsync(self._root_fd)

    def finish_attempt(self, job_id: str, attempt_id: str, record: JsonObject) -> JsonObject:
        """Create a terminal record while atomically honoring durable supersession."""

        identifier = queue_identifier(attempt_id, "attempt_id")
        normalized = dict(record)
        with locked_file(self._root_fd, ".queue-state.lock"):
            if _attempt_was_superseded(self.load_queue(), job_id, identifier):
                normalized.update(error_code="BENCH_ATTEMPT_SUPERSEDED", status="superseded")
            _validate_terminal_record(identifier, normalized)
            self.create_once_json(self.attempts_path / f"{identifier}.json", normalized)
            os.fsync(self._root_fd)
        return normalized

    def attempt_is_terminal(self, attempt_id: str) -> bool:
        identifier = queue_identifier(attempt_id, "attempt_id")
        try:
            record = load_json(
                self.attempts_path / f"{identifier}.json", "terminal attempt", canonical=True
            )
        except BenchmarkError:
            return False
        return (
            record.get("schema") == ATTEMPT_SCHEMA
            and record.get("attempt_id") == identifier
            and record.get("status") in {"failed", "succeeded", "superseded", "cancelled"}
        )

    def result_path(self, job_id: str, cell_id: str) -> Path:
        return (
            self.results_path
            / queue_identifier(job_id, "job_id")
            / queue_identifier(cell_id, "cell_id")
        )

    def publish_directory(
        self,
        temporary: Path,
        destination: Path,
        expected: JsonObject,
        attempt_id: str,
    ) -> bool:
        with locked_file(self._root_fd, ".queue-state.lock"):
            cell = find_queue_cell(
                self.load_queue(),
                require_string(expected["job_id"], "job_id"),
                require_string(expected["cell_id"], "cell_id"),
            )
            if cell["state"] != "running" or cell["attempt_id"] != attempt_id:
                raise BenchmarkError("BENCH_ATTEMPT_SUPERSEDED", "attempt no longer owns cell")
            job = find_queue_job(self.load_queue(), require_string(expected["job_id"], "job"))
            if job is not None and job["cancel_requested"]:
                raise BenchmarkError("BENCH_CANCELLED", "cancelled attempt cannot publish a result")
            source = anchored_relative(self.root, temporary)
            target = anchored_relative(self.root, destination)
            source_parent, source_leaf = open_parent_at(self._root_fd, source, create=False)
            target_parent, target_leaf = open_parent_at(self._root_fd, target, create=True)
            try:
                os.rename(
                    source_leaf,
                    target_leaf,
                    src_dir_fd=source_parent,
                    dst_dir_fd=target_parent,
                )
                os.fsync(target_parent)
                os.fsync(self._root_fd)
            except OSError as caught_error:
                if caught_error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                    return False
                raise BenchmarkError(
                    "BENCH_RESULT_PUBLISH", "immutable result publish failed"
                ) from caught_error
            finally:
                os.close(source_parent)
                os.close(target_parent)
            return True

    def queue_request(
        self,
        command: JsonObject,
        expected_revision: int,
        *,
        reject_duplicate: bool,
    ) -> AbstractContextManager[tuple[JsonObject, JsonObject, bool]]:
        """Public audited CAS interface; never exposes the store descriptor."""
        return apply_queue_request(
            self, command, expected_revision, reject_duplicate=reject_duplicate
        )

    @contextmanager
    def scheduling_transaction(self) -> Iterator[JsonObject]:
        """Hold rooted scheduling authority and durably publish only a changed state."""
        with locked_file(self._root_fd, ".queue-state.lock"):
            state = self.load_queue()
            original = canonical_json_bytes(state)
            yield state
            validate_queue(state)
            if canonical_json_bytes(state) != original:
                replace_queue(self._root_fd, state)


def _empty_queue(directory_identity: str) -> JsonObject:
    queue_id = sha256_bytes(
        canonical_json_bytes({"directory_identity": directory_identity, "schema": QUEUE_SCHEMA})
    )[:24]
    return {
        "jobs": [],
        "paused": False,
        "queue_id": "queue-" + queue_id,
        "requests": [],
        "revision": 0,
        "schema": QUEUE_SCHEMA,
    }


def _is_run_request(request: JsonObject) -> bool:
    """Requests retain hashes, not operations; recognize only the exact begin_attempt command."""
    return any(
        request["command_sha256"]
        == sha256_bytes(
            canonical_json_bytes(
                {
                    "actor": request["actor"],
                    "client_request_id": request["client_request_id"],
                    "job_id": request["job_id"],
                    "operation": "run",
                    "retry_abandoned": retry,
                }
            )
        )
        for retry in (False, True)
    )


def _job_status(
    store: FileStore, job: JsonObject, request: JsonObject | None, active: str | None
) -> JsonObject:
    attempt = None if request is None else queue_attempt_id(request)
    result: JsonObject = {**job, "latest_attempt_id": attempt, "error_code": None}
    if attempt is None:
        result["status"] = "cancelled" if job["cancel_requested"] else "queued"
        return result
    path = store.attempts_path / f"{attempt}.json"
    try:
        terminal = load_json(path, "latest terminal attempt", canonical=True)
    except BenchmarkError as error:
        if error.code != "BENCH_FILE_READ" or path.exists() or path.is_symlink():
            raise
        result["status"] = "running" if attempt == active else "interrupted"
        return result
    _validate_terminal_record(attempt, terminal)
    if terminal.get("job_id") != job["job_id"]:
        raise BenchmarkError("BENCH_ATTEMPT_RECORD", "terminal attempt names a different job")
    result["status"] = terminal["status"]
    code = terminal.get("error_code")
    result["error_code"] = None if code is None else require_string(code, "attempt error code")
    return result


def _attempt_was_superseded(state: JsonObject, job_id: str, attempt_id: str) -> bool:
    job = find_queue_job(state, job_id)
    if job is None:
        raise BenchmarkError("BENCH_QUEUE_JOB", "terminal attempt names an unknown job")
    return any(
        attempt_id
        in require_array(require_object(value, "queue cell")["superseded_attempt_ids"], "history")
        for value in require_array(job["cells"], "queue cells")
    )


def _validate_terminal_record(attempt_id: str, record: JsonObject) -> None:
    if (
        record.get("schema") != ATTEMPT_SCHEMA
        or record.get("attempt_id") != attempt_id
        or record.get("status") not in {"failed", "succeeded", "superseded", "cancelled"}
    ):
        raise BenchmarkError("BENCH_ATTEMPT_RECORD", "terminal attempt identity differs")
