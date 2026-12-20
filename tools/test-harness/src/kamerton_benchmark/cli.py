# source-exception: rules=SOURCE_MODULE_SIZE; reason=Public command surface; owner=Python harness
"""Development-only files-backed benchmark-orchestration command."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Never

from .benchmark_campaign.cli import register_benchmark_campaign_command
from .comparison.comparison_cli import register_comparison_commands
from .forward_session.plan_preparation import PreparationOptions, prepare_session_plan
from .forward_session.reference_cli import register_reference_commands
from .forward_session.runtime_observation import ObservationOptions, observe_session_runtime
from .jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    document_json_bytes,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
    validate_public_document,
)
from .learning.cli import register_learning_commands
from .machine.gpu_memory_probe import register_gpu_memory_probe_command
from .machine.measurement_cpu import observe_window
from .machine.readiness import observe_readiness
from .measurement.measurement_parameters import changed_check_statements, parse_fitness_overrides
from .measurement.measurement_report import REPORT_SCHEMA, measurement_campaign
from .models import BenchmarkPlan, is_measured_job, load_plan, plan_projection
from .preview.batch_trial import register_batch_trial_command
from .preview.preview_page import register_preview_page_command
from .publication.cli import register_publication_commands
from .results.busy_retries import (
    BUSY_RECORD_FOLDER,
    MACHINE_BUSY,
    run_with_busy_retries,
    wait_for_quiet_host,
    window_is_quiet,
)
from .results.execution import fail_attempt, run_job
from .results.report import derive_campaign_report
from .results.verify import result_verifications, verify_result_bundle
from .route_runner.cli import register_route_runner_command
from .storage.queue_authority import machine_lock
from .storage.queue_control import control_queue, default_actor, validate_actor
from .storage.store import FileStore
from .storage.watch import (
    POLL_INTERVAL_SECONDS,
    READINESS_INTERVAL_SECONDS,
    WatchCursor,
    watch_events,
)
from .training_timing.cli import register_training_commands, register_training_report_command

COMMAND_SCHEMA = "kamerton.benchmark-command-envelope/v1"
Handler = Callable[[argparse.Namespace, Path, FileStore], JsonObject]
_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_COMMAND_SCHEMA_FILE = "command-envelope.schema.json"
_CAMPAIGN_SCHEMA_FILE = "campaign-report.schema.json"
# Contract: errorEntry.message maxLength in command-envelope.schema.json. A longer refusal would
# fail its own envelope check, so failing bundles beyond it are counted instead of named.
_ERROR_MESSAGE_CHARACTERS = 4096


def main(argv: Sequence[str] | None = None) -> int:
    raw_arguments = list(sys.argv[1:] if argv is None else argv)
    output = "json" if "--json" in raw_arguments else "plain"
    command = "invalid"
    store: FileStore | None = None
    try:
        arguments = _create_parser().parse_args(raw_arguments)
        handler: Handler | None = getattr(arguments, "handler", None)
        if handler is None:
            raise BenchmarkError("BENCH_ARGUMENTS", "a subcommand is required")
        output = arguments.output
        command = require_string(arguments.command_name, "command name")
        repository_root, store = _resolve_roots(arguments)
        data = handler(arguments, repository_root, store)
        if command == "watch":
            store.close()
            return 0
        envelope: JsonObject = {
            "command": command,
            "data": data,
            "errors": [],
            "schema": COMMAND_SCHEMA,
            "status": "success",
        }
        validate_public_document(_REPOSITORY_ROOT, _COMMAND_SCHEMA_FILE, envelope)
        serialized = document_json_bytes(
            envelope, document_kind="command_envelope", description="command envelope", newline=True
        )
    except (BenchmarkError, OSError, RecursionError) as caught_error:
        code = "BENCH_FILESYSTEM"
        if isinstance(caught_error, RecursionError):
            code = "BENCH_JSON_STRUCTURE"
        if isinstance(caught_error, BenchmarkError):
            code = caught_error.code
        envelope = {
            "command": command,
            "data": None,
            "errors": [{"code": code, "message": str(caught_error)}],
            "schema": COMMAND_SCHEMA,
            "status": "error",
        }
        validate_public_document(_REPOSITORY_ROOT, _COMMAND_SCHEMA_FILE, envelope)
        serialized = document_json_bytes(
            envelope, description="command error envelope", newline=True
        )
    exit_code = int(envelope["status"] == "error")
    if store is not None:
        store.close()
    _render(envelope, serialized, output, error=exit_code != 0)
    return exit_code


def entrypoint() -> None:
    raise SystemExit(main())


def _plan_command(arguments: argparse.Namespace, root: Path, _store: FileStore) -> JsonObject:
    return plan_projection(load_plan(root, arguments.plan))


def _fitness_check_pairs(checks: Sequence[str]) -> tuple[str, ...]:
    return tuple(f"{name}={value}" for name, value in parse_fitness_overrides(list(checks)).items())


def _add_fitness_check_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--fitness-check",
        action="append",
        default=[],
        metavar="NAME=VALUE|off",
        help=(
            "change one machine fitness check of this plan: NAME is a plan threshold "
            "(cpu_busy_percent_max, gpu_busy_percent_max, competing_accelerator_processes_max, "
            "load_average_1m_max, mains_required), VALUE a new limit or off; repeatable. The "
            "report records default and new value; the result is never publishable or a "
            "reference. Correctness, identity and the machine lock cannot be changed."
        ),
    )


def _prepare_session_plan_command(
    arguments: argparse.Namespace, root: Path, store: FileStore
) -> JsonObject:
    return prepare_session_plan(
        root,
        arguments.settings,
        arguments.lock,
        store,
        options=PreparationOptions(
            arguments.gpu_device_path,
            arguments.runtime_observation,
            arguments.workload_profile,
            _fitness_check_pairs(arguments.fitness_check),
            standalone_cpu_build=bool(arguments.standalone_cpu_build),
        ),
    )


def _configure_session_plan(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument(
        "--workload-profile",
        type=Path,
        help="shared diagnostic network profile; omit for the stored-answer smoke workload",
    )
    parser.add_argument("--lock", required=True, type=Path, help="absolute shared lock path")
    parser.add_argument(
        "--gpu-device-path", type=Path, help="GPU routes only: explicit device directory under /sys"
    )
    parser.add_argument(
        "--runtime-observation",
        type=Path,
        help="Julia/Python: runtime-identity.json from observe-session-runtime (no launch here)",
    )
    parser.add_argument(
        "--standalone-cpu-build",
        action="store_true",
        help=(
            "CPU routes only: use the engine's standalone CPU build recipe on hosts without "
            "ROCm; standalone CPU results are never publishable"
        ),
    )
    _add_fitness_check_argument(parser)
    _finish_parser(parser, "prepare-session-plan", _prepare_session_plan_command)


def _observe_session_runtime_command(
    arguments: argparse.Namespace, root: Path, _store: FileStore
) -> JsonObject:
    return observe_session_runtime(
        root,
        arguments.settings,
        arguments.lock,
        options=ObservationOptions(
            gpu_device_path=arguments.gpu_device_path,
            fitness_overrides=_fitness_check_pairs(arguments.fitness_check),
            standalone_cpu_build=bool(arguments.standalone_cpu_build),
        ),
    )


def _configure_runtime_observation(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path, help="absolute shared lock path")
    parser.add_argument(
        "--gpu-device-path", type=Path, help="GPU routes only: device directory under /sys"
    )
    parser.add_argument(
        "--standalone-cpu-build",
        action="store_true",
        help=(
            "CPU routes only: observe a standalone CPU route on hosts without ROCm; "
            "standalone CPU results are never publishable"
        ),
    )
    _add_fitness_check_argument(parser)
    _finish_parser(parser, "observe-session-runtime", _observe_session_runtime_command)


def _queue_add_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    plan = load_plan(root, arguments.plan)
    request, changed = store.add_job(
        plan,
        expected_revision=arguments.expected_revision,
        client_request_id=arguments.client_request_id,
    )
    return {
        "changed": changed,
        "client_request_id": request["client_request_id"],
        "job_id": request["job_id"],
        "kind": "queue_add",
        "resulting_revision": request["resulting_revision"],
    }


def _queue_list_command(
    _arguments: argparse.Namespace,
    _root: Path,
    store: FileStore,
) -> JsonObject:
    state = store.load_queue()
    return {
        "jobs": [job for job in store.job_statuses(state) if not job["removed"]],
        "kind": "queue_list",
        "queue_id": state["queue_id"],
        "revision": state["revision"],
        "paused": state["paused"],
    }


def _control_command(arguments: argparse.Namespace, _root: Path, store: FileStore) -> JsonObject:
    return control_queue(
        store,
        arguments.queue_command,
        arguments.job_id,
        arguments.expected_revision,
        arguments.client_request_id,
    )


@contextmanager
def _interruptible_watch() -> Iterator[None]:
    """Let watch exit cleanly on SIGINT even when a background parent ignores SIGINT.

    Overriding an inherited SIG_IGN here is intentional: SIGINT is how the TUI stops
    follow-mode watch, so ignoring it would leave the child running until SIGKILL.
    """
    previous = signal.getsignal(signal.SIGINT)
    restore = previous == signal.SIG_IGN and threading.current_thread() is threading.main_thread()
    try:
        if restore:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        yield
    finally:
        if restore:
            signal.signal(signal.SIGINT, previous)


def _watch_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    if not arguments.jsonl:
        raise BenchmarkError(
            "BENCH_ARGUMENTS", "watch requires --jsonl; UI clients use events only"
        )
    cursor = WatchCursor()
    with _interruptible_watch():
        try:
            readiness = observe_readiness()
            next_readiness = time.monotonic() + READINESS_INTERVAL_SECONDS
            while True:
                if time.monotonic() >= next_readiness:
                    readiness = observe_readiness()
                    next_readiness = time.monotonic() + READINESS_INTERVAL_SECONDS
                for event in cursor.changed_events(watch_events(store, root, readiness)):
                    sys.stdout.buffer.write(document_json_bytes(event, newline=True))
                    sys.stdout.buffer.flush()
                if not arguments.follow:
                    break
                time.sleep(POLL_INTERVAL_SECONDS)
        except KeyboardInterrupt:
            pass
    return {}


def _readiness_command(
    _arguments: argparse.Namespace,
    _root: Path,
    _store: FileStore,
) -> JsonObject:
    return observe_readiness()


# Serial queue; owner=Python harness
def _run_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    jobs = store.jobs() if arguments.job_id is not None else store.job_statuses(store.load_queue())
    selected = [
        job
        for job in jobs
        if (
            job.get("job_id") == arguments.job_id
            if arguments.job_id is not None
            else _runnable(job, resume_busy=arguments.retry_when_busy)
        )
    ]
    if not selected:
        raise BenchmarkError("BENCH_QUEUE_EMPTY", "no matching runnable development job exists")
    if arguments.dry_run:
        _announce_changed_checks(selected, root)
        return {
            "dry_run": True,
            "job_ids": [job["job_id"] for job in selected],
            "kind": "run",
            "orchestration_only": True,
            "publication_eligible": False,
        }
    if arguments.expected_revision is None or arguments.client_request_id is None:
        raise BenchmarkError(
            "BENCH_ARGUMENTS",
            "non-dry run requires --expected-revision and --client-request-id",
        )
    attempts: list[JsonValue] = []
    failures: list[str] = []
    with store.runner_authority():
        for ordinal, job in enumerate(selected):
            request_id = (
                arguments.client_request_id
                if len(selected) == 1
                else f"{arguments.client_request_id}-{ordinal}"
            )
            try:
                plan = load_plan(root, Path(require_string(job["plan_path"], "job plan path")))
            except (BenchmarkError, OSError) as error:
                attempt_id = _begin_queued_attempt(
                    arguments, store, job, request_id, first=ordinal == 0
                )
                fail_attempt(store, str(job["job_id"]), attempt_id, error, [])
                failures.append(f"{job['job_id']}:{getattr(error, 'code', 'BENCH_FILESYSTEM')}")
                continue
            _announce_plan_checks(job, plan)
            run = _QueuedRun(arguments, root, store)
            queued = _Job(job, plan, request_id, ordinal == 0)
            try:
                attempts.append(run.with_busy_retries(queued))
            except BenchmarkError as error:
                # A refusal before any attempt began (a lock held elsewhere, a stale revision)
                # refuses the run; only an attempt's own failure is the job's result.
                if error.code == MACHINE_BUSY or not queued.begun:
                    raise
                detail = str(error).strip()
                failures.append(
                    f"{job['job_id']}:{error.code}: {detail}"
                    if detail
                    else f"{job['job_id']}:{error.code}"
                )
    if failures:
        raise BenchmarkError(
            "BENCH_JOB_FAILED",
            "terminal attempts/results retained; failures: " + ",".join(failures),
        )
    return _run_projection(attempts)


def _announce_changed_checks(jobs: list[JsonObject], root: Path) -> None:
    """A preview's first output: a plan with a changed fitness check is not publishable."""
    for job in jobs:
        try:
            plan = load_plan(root, Path(require_string(job["plan_path"], "job plan path")))
        except BenchmarkError, OSError:
            continue  # The run itself refuses and records an unreadable plan.
        _announce_plan_checks(job, plan)


def _announce_plan_checks(job: JsonObject, plan: BenchmarkPlan) -> None:
    parameters = plan.measurement_parameters
    changed = (
        []
        if parameters is None
        else changed_check_statements(require_object(parameters["fitness"], "fitness"))
    )
    if changed:
        print(
            f"NOT PUBLISHABLE: job {job['job_id']} runs with changed machine fitness checks: "
            + "; ".join(changed),
            file=sys.stderr,
            flush=True,
        )
    if any(
        isinstance(cell.route_binding, dict) and cell.route_binding.get("standalone_cpu_build")
        for cell in plan.cells
    ):
        print(
            f"NOT PUBLISHABLE: job {job['job_id']} runs with --standalone-cpu-build",
            file=sys.stderr,
            flush=True,
        )


def _begin_queued_attempt(
    arguments: argparse.Namespace,
    store: FileStore,
    job: JsonObject,
    request_id: str,
    *,
    first: bool,
) -> str:
    """The run's first attempt checks the caller's revision; later ones follow the queue's own."""
    return store.begin_attempt(
        require_string(job["job_id"], "job_id"),
        expected_revision=arguments.expected_revision
        if first
        else require_integer(store.load_queue()["revision"], 0, (1 << 53) - 1, "revision"),
        client_request_id=request_id,
        retry_abandoned=arguments.retry_abandoned,
    )


def _runnable(job: JsonObject, *, resume_busy: bool) -> bool:
    """Queued; with busy retries, also a job stopped after busy failures, so that the run resumes
    where the last one stopped."""
    if job["removed"] or job["cancel_requested"]:
        return False
    return job["status"] == "queued" or (
        resume_busy and job["status"] == "failed" and job["error_code"] == MACHINE_BUSY
    )


@dataclass(frozen=True, slots=True)
class _Job:
    """One queued job of this run: its queue record, its loaded plan and the run's request id."""

    record: JsonObject
    plan: BenchmarkPlan
    request_id: str
    first: bool
    # Attempts begun so far. The caller's queue revision guards the run's first queue change, which
    # a refusal before any attempt began (a held lock) has not made yet.
    begun: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _QueuedRun:
    """One `run` command's view of the queue: the caller's arguments, the checkout and the store."""

    arguments: argparse.Namespace
    root: Path
    store: FileStore

    def with_busy_retries(self, job: _Job) -> JsonValue:
        """One queued job; with --retry-when-busy, run again on the same files while the machine is
        only busy."""
        if not self.arguments.retry_when_busy:
            return self._attempt(job, 1)
        job_id = require_string(job.record["job_id"], "job_id")
        return run_with_busy_retries(
            job_id,
            lambda attempt: self._attempt(job, attempt),
            lambda: wait_for_quiet_host(lambda: window_is_quiet(observe_window())),
            lambda record: self.store.create_once_json(
                self.store.create_directory(BUSY_RECORD_FOLDER)
                / f"{job.request_id}.attempt-{record['attempt']}.json",
                record,
            ),
        )

    def _attempt(self, job: _Job, attempt: int) -> JsonValue:
        parameters = job.plan.measurement_parameters
        assert parameters is not None
        authority = (
            machine_lock(Path(require_string(parameters["lock_identity"], "plan lock")))
            if is_measured_job(job.plan)
            else nullcontext(None)
        )
        # Held-lock refusal precedes attempt mutation; all jobs run serially.
        with authority as lock:
            attempt_id = _begin_queued_attempt(
                self.arguments,
                self.store,
                job.record,
                job.request_id if attempt == 1 else f"{job.request_id}-busy-{attempt}",
                first=job.first and not job.begun,
            )
            job.begun.append(attempt_id)
            return run_job(
                self.root,
                self.store,
                job.record,
                attempt_id,
                retry_abandoned=self.arguments.retry_abandoned,
                acquired_lock=lock,
                busy_retries=self.arguments.retry_when_busy,
            )


def _run_projection(attempts: list[JsonValue]) -> JsonObject:
    return {
        "attempts": attempts,
        "dry_run": False,
        "kind": "run",
        "measurement_claim": "none",
        "orchestration_only": True,
        "publication_eligible": False,
        "real_phase_cell_status": "ordinary_protocol_diagnostics_completed",
    }


def _report_command(arguments: argparse.Namespace, _root: Path, store: FileStore) -> JsonObject:
    if arguments.bundle and arguments.job_id:
        raise BenchmarkError("BENCH_ARGUMENTS", "report selects --bundle or --job-id, not both")
    bundles = _resolve_bundles(arguments.bundle, store, job_id=arguments.job_id)
    reports: list[JsonObject] = []
    for bundle in bundles:
        verify_result_bundle(bundle)
        report = load_json(
            bundle / "report.json", "cell report", canonical=True, document_kind="report"
        )
        if arguments.job_id is not None and report.get("job_id") != arguments.job_id:
            raise BenchmarkError(
                "BENCH_RESULTS_JOB_ID",
                "selected job differs from the verified bundle's job identity",
            )
        reports.append(report)
    if any(report.get("schema") == REPORT_SCHEMA for report in reports):
        return measurement_campaign(reports)
    campaign = derive_campaign_report(reports)
    validate_public_document(_REPOSITORY_ROOT, _CAMPAIGN_SCHEMA_FILE, campaign)
    return campaign


def _verify_command(arguments: argparse.Namespace, _root: Path, store: FileStore) -> JsonObject:
    bundles = _resolve_bundles(arguments.bundle, store)
    receipts: list[JsonValue] = [verify_result_bundle(bundle) for bundle in bundles]
    return {
        "benchmark_fitness_claim": "none",
        "bundle_count": len(receipts),
        "engine_executed": False,
        "hardware_probed": False,
        "kind": "verify",
        "measurement_claim": "none",
        "orchestration_only": True,
        "publication_eligible": False,
        "real_phase_cell_status": "ordinary_protocol_diagnostics_completed",
        "receipts": receipts,
    }


def _resolve_bundles(
    supplied: list[Path] | None, store: FileStore, *, job_id: str | None = None
) -> list[Path]:
    if supplied:
        return [path.resolve(strict=True) for path in supplied]
    bundles: list[Path] = []
    failures: list[str] = []
    try:
        job_directories = sorted(store.results_path.iterdir())
    except OSError:
        job_directories = []
    for job_directory in job_directories:
        if job_id is not None and job_directory.name != job_id:
            continue
        if job_directory.is_symlink() or not job_directory.is_dir():
            continue
        for cell_bank in sorted(job_directory.iterdir()):
            outcomes = list(result_verifications(cell_bank))
            # Each cell still contributes its first complete result; no failure is skipped.
            bundles.extend([bundle for bundle, failure in outcomes if failure is None][:1])
            failures.extend(
                f"{bundle.relative_to(store.root).as_posix()} ({failure.code})"
                for bundle, failure in outcomes
                if failure is not None
            )
    if failures:
        raise BenchmarkError("BENCH_RESULTS_UNVERIFIED", _unverified_message(failures))
    if not bundles:
        raise BenchmarkError("BENCH_RESULTS_EMPTY", "no complete development result bundle exists")
    return bundles


def _unverified_message(failures: list[str]) -> str:
    """Name each failing bundle with its own code while the envelope message limit allows."""
    # The first name always fits (derived): results/<job>/<cell>/<bundle> has three directory
    # names of at most 255 bytes each (Linux NAME_MAX), so one entry stays below 900 characters.
    message = "result bundles failed verification: " + failures[0]
    for named, failure in enumerate(failures[1:], start=1):
        # Keep room to say how many failures stay unnamed when this one no longer fits.
        rest = f"; {len(failures) - named} more not listed"
        if len(message) + len("; ") + len(failure) + len(rest) > _ERROR_MESSAGE_CHARACTERS:
            return message + rest
        message += "; " + failure
    return message


def _resolve_roots(arguments: argparse.Namespace) -> tuple[Path, FileStore]:
    try:
        root = arguments.repository_root.resolve(strict=True)
    except OSError as caught_error:
        raise BenchmarkError(
            "BENCH_REPOSITORY_ROOT", "repository root is unavailable"
        ) from caught_error
    if not (root / ".git").exists():
        raise BenchmarkError("BENCH_REPOSITORY_ROOT", "repository root is not a Git worktree")
    supplied_state: Path | None = arguments.state_root
    state = supplied_state if supplied_state is not None else Path("build/benchmark")
    candidate = state if state.is_absolute() else root / state
    resolved_state = candidate.absolute()
    try:
        resolved_state.relative_to(root / "build/benchmark")
    except ValueError as caught_error:
        raise BenchmarkError(
            "BENCH_STATE_ROOT", "benchmark state root must remain below build/benchmark"
        ) from caught_error
    supplied_actor = getattr(arguments, "actor", None)
    actor = default_actor() if supplied_actor is None else validate_actor(supplied_actor)
    return root, FileStore(resolved_state, actor=actor)


def _render(envelope: JsonObject, serialized: bytes, output: str, *, error: bool) -> None:
    stream = sys.stderr if error and output == "plain" else sys.stdout
    if output == "json":
        stream.buffer.write(serialized)
        return
    if not error and envelope["command"] == "queue.list":
        data = require_object(envelope["data"], "queue list")
        print(
            f"queue={data['queue_id']} revision={data['revision']} paused={data['paused']}",
            file=stream,
        )
        for value in require_array(data["jobs"], "jobs"):
            job = require_object(value, "job")
            code = (
                ""
                if job["error_code"] is None
                else " error=" + canonical_json_bytes(job["error_code"]).decode("utf-8")
            )
            print(f"{job['job_id']} {job['plan_id']} {job['status']}{code}", file=stream)
        return
    print(f"command={envelope['command']}", file=stream)
    print(f"status={envelope['status']}", file=stream)
    if error:
        first_error = require_object(require_array(envelope["errors"], "errors")[0], "first error")
        print(f"error={first_error['code']}: {first_error['message']}", file=stream)
    else:
        rendered = canonical_json_bytes(envelope["data"]).decode("utf-8")
        print(f"data={rendered}", file=stream)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise BenchmarkError("BENCH_ARGUMENTS", message)


def _create_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(prog="kamerton-benchmark", description=__doc__)
    commands = parser.add_subparsers(dest="command", parser_class=_ArgumentParser)
    plan = commands.add_parser("plan", help="validate and project one development plan")
    plan.add_argument("--plan", required=True, type=Path)
    _finish_parser(plan, "plan", _plan_command)
    _configure_session_plan(
        commands.add_parser(
            "prepare-session-plan",
            help="write a runnable forward-session plan from committed settings and this build",
        )
    )
    _configure_runtime_observation(
        commands.add_parser(
            "observe-session-runtime",
            help=(
                "LAUNCH untimed ordinary Julia/Python probes under the common machine lock. "
                "Standalone output is diagnostic, not a benchmark result."
            ),
        )
    )
    queue = commands.add_parser(
        "queue", help="list, add, remove, pause, resume, or cancel queue work"
    )
    _configure_queue(queue)
    watch = commands.add_parser("watch", help="versioned disposable JSONL progress; future UI seam")
    watch.add_argument("--jsonl", action="store_true", help="emit versioned JSONL events")
    watch.add_argument("--follow", action="store_true", help="continue observing until interrupted")
    _finish_parser(watch, "watch", _watch_command, output_options=False)
    readiness = commands.add_parser("readiness", help="observe development warnings")
    _finish_parser(readiness, "readiness", _readiness_command)
    _configure_run_command(
        commands.add_parser(
            "run",
            help=(
                "run queued dotnet_educational orchestration diagnostics. "
                "Standalone output is diagnostic, not a benchmark result."
            ),
        )
    )
    report = commands.add_parser(
        "report",
        help=(
            "render verified descriptive results. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    report.add_argument("--bundle", action="append", type=Path)
    report.add_argument("--job-id", help="report only this job's verified complete results")
    _finish_parser(report, "report", _report_command)
    verify = commands.add_parser("verify", help="hardware-free byte-exact replay")
    verify.add_argument("--bundle", action="append", type=Path)
    _finish_parser(verify, "verify", _verify_command)
    comparison = commands.add_parser("comparison", help="diagnostic ABBA comparison of two builds")
    register_comparison_commands(comparison, _finish_parser)
    learning = commands.add_parser(
        "learning", help="optional dataset download and explicit learning checks"
    )
    register_learning_commands(learning, _finish_parser)
    register_publication_commands(commands, _finish_parser)
    register_preview_page_command(commands, _finish_parser)
    register_reference_commands(commands, _finish_parser)
    register_route_runner_command(commands, _finish_parser, _add_fitness_check_argument)
    register_batch_trial_command(commands, _finish_parser)
    register_training_commands(commands, _finish_parser, _add_fitness_check_argument)
    register_training_report_command(commands, _finish_parser)
    register_gpu_memory_probe_command(commands, _finish_parser)
    register_benchmark_campaign_command(commands, _finish_parser)
    return parser


def _configure_run_command(run: argparse.ArgumentParser) -> None:
    """Register queue runner arguments on the standalone diagnostic run command."""
    run.add_argument("--job-id")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--expected-revision", type=int)
    run.add_argument("--client-request-id")
    run.add_argument("--retry-abandoned", action="store_true")
    run.add_argument(
        "--retry-when-busy",
        action="store_true",
        help="run a job refused only because the machine was busy again, after a quiet wait (at"
        " most three attempts); a later run with this option and a new --client-request-id"
        " resumes at a job stopped that way",
    )
    run.add_argument(
        "--actor",
        default=default_actor(),
        help="audit label only; not authentication",
    )
    _finish_parser(run, "run", _run_command)


def _configure_queue(queue: argparse.ArgumentParser) -> None:
    """Register the queue's creation, observation and control commands together."""
    commands = queue.add_subparsers(dest="queue_command", parser_class=_ArgumentParser)
    addition = commands.add_parser("add", help="idempotently append one logical job")
    addition.add_argument("--plan", required=True, type=Path)
    addition.add_argument("--expected-revision", required=True, type=int)
    addition.add_argument("--client-request-id", required=True)
    addition.add_argument(
        "--actor",
        default=default_actor(),
        help="audit label (default: OS username); not authentication",
    )
    _finish_parser(addition, "queue.add", _queue_add_command)
    listing = commands.add_parser("list", help="list logical queue intents")
    _finish_parser(listing, "queue.list", _queue_list_command)
    for operation in ("remove", "pause", "resume", "cancel"):
        control = commands.add_parser(
            operation,
            help={
                "remove": "remove a queued job only",
                "pause": "pause NEXT dispatch; never pause in-flight train",
                "resume": "resume dispatch",
                "cancel": "stop running attempt; retain cancelled partial evidence, never a result",
            }[operation],
        )
        control.add_argument("--job-id", required=operation in {"remove", "cancel"})
        control.add_argument("--expected-revision", required=True, type=int)
        control.add_argument("--client-request-id", required=True)
        control.add_argument(
            "--actor",
            default=default_actor(),
            help="audit label (default: OS username); not authentication",
        )
        _finish_parser(control, "queue." + operation, _control_command)


def _finish_parser(
    parser: argparse.ArgumentParser, command: str, handler: Handler, *, output_options: bool = True
) -> None:
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--state-root", type=Path)
    if output_options:
        outputs = parser.add_mutually_exclusive_group()
        outputs.add_argument("--json", dest="output", action="store_const", const="json")
        outputs.add_argument("--plain", dest="output", action="store_const", const="plain")
    parser.set_defaults(output="plain", command_name=command, handler=handler)


__all__ = ["COMMAND_SCHEMA", "entrypoint", "main"]
