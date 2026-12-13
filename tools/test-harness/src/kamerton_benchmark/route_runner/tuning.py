"""Tuning-store inspection, scoped environment, and untimed fill/replay plan execution."""

from __future__ import annotations

import os
import re
import secrets
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..machine.measurement_cpu import observe_window
from ..models import is_measured_job, load_plan
from ..publication.same_computation import (
    NO_TUNING_CHOICES,
    PHASE_VARIABLE,
    STORE_VARIABLE,
    tuning_choices,
)
from ..results.busy_retries import (
    BUSY_RECORD_FOLDER,
    run_with_busy_retries,
    wait_for_quiet_host,
    window_is_quiet,
)
from ..results.execution import run_job
from ..storage.queue_authority import machine_lock
from ..storage.store import FileStore
from .choice_source import summarize_choice_source
from .tuning_markers import (
    WorkloadFillScope,
    record_filled_workload,
    route_workload_key,
    training_workload_key,
    workload_marker_present,
)

_JAX_TUNING_ROOT = "jax-autotune"
_REACTANT_TUNING_ROOT = "reactant-autotune"
_REACTANT_CONTEXTS_DIR = "device-contexts"
_JAX_CONTEXT_DEPTH = 2
_REACTANT_CONTEXT_DEPTH = 3
_XLA_CHOICE_DIRECTORY = "xla_gpu_per_fusion_autotune_cache_dir"
_NON_NEGATIVE_DIGITS = re.compile(r"[0-9]+\Z", flags=re.ASCII)


@dataclass(frozen=True, slots=True)
class TuningFillRequest:
    """Parameters for an untimed tuning-store fill launch."""

    route_id: str
    tuning_roots: tuple[str, ...]
    reads_tuning_phase: bool
    correctness_plan: Path
    store_path: Path
    mode: str
    workload_key: str
    fill_environment: tuple[tuple[str, str], ...] = ()
    require_store_change_from_sha256: str | None = None


def _load_xla_context_document(context_path: Path) -> JsonObject:
    try:
        return load_json(context_path, "XLA tuning context")
    except (BenchmarkError, OSError) as error:
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY",
            f"malformed XLA tuning context {context_path.name}: {error}",
        ) from error


def _parse_reactant_context(context_path: Path) -> tuple[int, bool]:
    """Read Reactant context.json fail-closed and check host-observable kernel match."""
    document = _load_xla_context_document(context_path)
    if "autotune_level" not in document:
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY",
            f"XLA tuning context {context_path.name} lacks autotune_level",
        )
    level = document["autotune_level"]
    parsed_level: int | None = None
    if isinstance(level, int) and not isinstance(level, bool) and level >= 0:
        parsed_level = level
    elif isinstance(level, str) and _NON_NEGATIVE_DIGITS.fullmatch(level) is not None:
        parsed_level = int(level)
    if parsed_level is None:
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY",
            f"invalid autotune_level in XLA tuning context {context_path.name}",
        )
    uname = os.uname()
    kernel_release = document.get("kernel_release")
    kernel_version = document.get("kernel_version")
    host_matches = (kernel_release is None or kernel_release == uname.release) and (
        kernel_version is None or kernel_version == uname.version
    )
    return parsed_level, host_matches


def _validate_jax_tuning_context(context_path: Path) -> bool:
    """Validate a JAX tuning context.json fail-closed and check current XLA_FLAGS match."""
    document = _load_xla_context_document(context_path)
    xla_flags = document.get("xla_flags")
    if not isinstance(xla_flags, str):
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY",
            f"JAX tuning context {context_path.name} lacks string xla_flags",
        )
    return xla_flags == os.environ.get("XLA_FLAGS", "")


def _jax_root_populated(store: Path, root_name: str, files: Sequence[JsonValue]) -> bool:
    contexts: dict[tuple[str, ...], bool] = {}
    fusion_dirs: set[tuple[str, ...]] = set()
    for item in files:
        relative = PurePosixPath(require_string(require_object(item, "file")["path"], "path"))
        parts = relative.parts
        if relative.name == "context.json":
            if len(parts) != _JAX_CONTEXT_DEPTH:
                raise BenchmarkError(
                    "BENCH_TUNING_CHOICES_ENTRY",
                    f"misplaced JAX tuning context {relative.as_posix()}",
                )
            contexts[parts[:1]] = _validate_jax_tuning_context(store / root_name / relative)
        elif len(parts) > _JAX_CONTEXT_DEPTH and parts[1] == _XLA_CHOICE_DIRECTORY:
            fusion_dirs.add(parts[:1])
    if contexts:
        matching = [ctx_dir for ctx_dir, matches in contexts.items() if matches]
        return bool(matching) and all(ctx_dir in fusion_dirs for ctx_dir in matching)
    return bool(fusion_dirs)


def _reactant_root_state(
    store: Path, root_name: str, files: Sequence[JsonValue]
) -> tuple[bool, bool]:
    contexts: dict[tuple[str, ...], tuple[int, bool]] = {}
    fusion_dirs: set[tuple[str, ...]] = set()
    for item in files:
        relative = PurePosixPath(require_string(require_object(item, "file")["path"], "path"))
        parts = relative.parts
        if relative.name == "context.json":
            if len(parts) != _REACTANT_CONTEXT_DEPTH or parts[0] != _REACTANT_CONTEXTS_DIR:
                raise BenchmarkError(
                    "BENCH_TUNING_CHOICES_ENTRY",
                    f"misplaced Reactant tuning context {relative.as_posix()}",
                )
            contexts[parts[:2]] = _parse_reactant_context(store / root_name / relative)
        elif (
            len(parts) > _REACTANT_CONTEXT_DEPTH
            and parts[0] == _REACTANT_CONTEXTS_DIR
            and parts[2] == _XLA_CHOICE_DIRECTORY
        ):
            fusion_dirs.add(parts[:2])
    if contexts:
        matching = {ctx_dir: level for ctx_dir, (level, matches) in contexts.items() if matches}
        populated = bool(matching) and all(
            level == 0 or ctx_dir in fusion_dirs for ctx_dir, level in matching.items()
        )
        needs_marker = any(level != 0 for level in matching.values())
        return populated, needs_marker
    return bool(fusion_dirs), True


def _tuning_root_state(
    store: Path, root_name: str, files: Sequence[JsonValue], *, xla: bool
) -> tuple[bool, bool]:
    if not xla:
        return bool(files), True
    if root_name == _JAX_TUNING_ROOT:
        return _jax_root_populated(store, root_name, files), True
    if root_name == _REACTANT_TUNING_ROOT:
        return _reactant_root_state(store, root_name, files)
    raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"unsupported XLA tuning root {root_name!r}")


def _roots_choice_state(
    store: Path, roots: Sequence[str], *, xla: bool
) -> tuple[bool, bool, list[str]]:
    """Inspect declared roots: return (all_populated, needs_marker, empty_root_names)."""
    if not roots:
        return True, False, []
    manifest = tuning_choices(roots, {STORE_VARIABLE: str(store)})
    if manifest == NO_TUNING_CHOICES:
        return True, False, []
    rows = require_array(require_object(manifest, "tuning choices")["roots"], "roots")
    needs_workload_marker = False
    empty_roots: list[str] = []
    for entry in rows:
        row = require_object(entry, "tuning root")
        root_name = require_string(row["root"], "root")
        if row.get("status") != "present":
            empty_roots.append(root_name)
            continue
        files = require_array(row["files"], "files")
        populated, requires_marker = _tuning_root_state(store, root_name, files, xla=xla)
        if not populated:
            empty_roots.append(root_name)
        needs_workload_marker = needs_workload_marker or requires_marker
    return not empty_roots, needs_workload_marker, empty_roots


def roots_populated(store: Path, roots: Sequence[str], *, xla: bool) -> bool:
    """Whether every declared tuning root currently holds non-empty choices for this host."""
    all_populated, _needs_marker, _empty = _roots_choice_state(store, roots, xla=xla)
    return all_populated


def tuning_store_populated(
    store: Path,
    roots: Sequence[str],
    *,
    xla: bool,
    scope: WorkloadFillScope,
) -> bool:
    """Whether every declared tuning root already holds saved choices for the host and workload."""
    all_populated, needs_workload_marker, _empty = _roots_choice_state(store, roots, xla=xla)
    if not all_populated:
        return False
    if needs_workload_marker:
        return workload_marker_present(store, roots, xla=xla, scope=scope)
    return True


def planned_fill_status(
    roots: Sequence[str],
    *,
    xla: bool,
    store_path: Path | None,
    mode: str,
    scope: WorkloadFillScope,
) -> str:
    """Report the fill action planned for one route without executing any engine."""
    if not roots:
        return "not_applicable"
    if mode == "never":
        return "skipped"
    if mode == "always" or store_path is None:
        return "planned"
    if tuning_store_populated(store_path, roots, xla=xla, scope=scope):
        return "already_populated"
    return "planned"


@contextmanager
def scoped_tuning_environment(
    store_path: Path | None,
    phase: str | None,
    *,
    extra_environment: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
) -> Iterator[None]:
    """Temporarily set machine-local tuning variables and restore the exact prior environment."""
    updates: dict[str, str | None] = {
        STORE_VARIABLE: None if store_path is None else str(store_path),
        PHASE_VARIABLE: phase,
    }
    if extra_environment is not None:
        updates.update(dict(extra_environment))
    previous = {name: os.environ.get(name) for name in updates}
    try:
        for name, value in updates.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, prior in previous.items():
            if prior is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = prior


@dataclass(frozen=True, slots=True)
class AttemptDispatchBinding:
    """Optional caller-owned request ID and pre-launch hook for durable attempt tracking."""

    run_request_id: str
    on_attempt_started: Callable[[str, str, str, str], None] | None = None


def execute_plan_in_store(
    root: Path,
    route_store: FileStore,
    plan_path: Path,
    *,
    retry_when_busy: bool,
    dispatch: AttemptDispatchBinding | None = None,
) -> JsonObject:
    """Queue and execute one prepared plan inside an isolated child store."""
    plan = load_plan(root, plan_path)
    parameters = plan.measurement_parameters
    state = route_store.load_queue()
    revision = require_integer(state["revision"], 0, (1 << 53) - 1, "revision")
    token = secrets.token_hex(4)
    add_request, _changed = route_store.add_job(
        plan,
        expected_revision=revision,
        client_request_id=f"add-{plan.plan_id[:48]}-{token}",
    )
    job_id = require_string(add_request["job_id"], "job_id")
    job = next(item for item in route_store.jobs() if item.get("job_id") == job_id)
    run_request_id = (
        dispatch.run_request_id if dispatch is not None else f"run-{plan.plan_id[:48]}-{token}"
    )
    lock_target = Path(require_string(parameters["lock_identity"], "plan lock"))

    def run_attempt(attempt_number: int) -> JsonValue:
        authority = machine_lock(lock_target) if is_measured_job(plan) else nullcontext(None)
        with authority as lock:
            current_rev = require_integer(
                route_store.load_queue()["revision"], 0, (1 << 53) - 1, "revision"
            )
            request_id = (
                run_request_id if attempt_number == 1 else f"{run_request_id}-busy-{attempt_number}"
            )
            attempt_id = route_store.begin_attempt(
                job_id,
                expected_revision=current_rev,
                client_request_id=request_id,
                retry_abandoned=False,
            )
            if dispatch is not None and dispatch.on_attempt_started is not None:
                dispatch.on_attempt_started(job_id, attempt_id, plan.plan_id, plan.source_sha256)
            return run_job(
                root,
                route_store,
                job,
                attempt_id,
                retry_abandoned=False,
                acquired_lock=lock,
                busy_retries=retry_when_busy,
            )

    with route_store.runner_authority():
        if not retry_when_busy:
            return require_object(run_attempt(1), "attempt result")
        return require_object(
            run_with_busy_retries(
                job_id,
                run_attempt,
                lambda: wait_for_quiet_host(lambda: window_is_quiet(observe_window())),
                lambda record: route_store.create_once_json(
                    route_store.create_directory(BUSY_RECORD_FOLDER)
                    / f"{run_request_id}.attempt-{record['attempt']}.json",
                    record,
                ),
            ),
            "attempt result",
        )


def _execute_tuning_fill(root: Path, fill_store: FileStore, fill: TuningFillRequest) -> None:
    if fill.reads_tuning_phase:
        with scoped_tuning_environment(
            fill.store_path, "tuning", extra_environment=fill.fill_environment
        ):
            try:
                execute_plan_in_store(
                    root, fill_store, fill.correctness_plan, retry_when_busy=False
                )
            except BenchmarkError as error:
                if error.code == "BENCH_TUNING_FILL":
                    return
                raise
        raise BenchmarkError(
            "BENCH_TUNING_FILL_INCOMPLETE",
            "untimed XLA tuning fill did not terminate with BENCH_TUNING_FILL",
        )
    with scoped_tuning_environment(fill.store_path, None, extra_environment=fill.fill_environment):
        try:
            execute_plan_in_store(root, fill_store, fill.correctness_plan, retry_when_busy=False)
        except BenchmarkError as error:
            if error.code == "BENCH_TUNING_CHOICES_CHANGED":
                return
            raise


def run_tuning_fill(root: Path, parent_store: FileStore, fill: TuningFillRequest) -> str:
    """Fill a cold tuning store using only the untimed correctness plan."""
    if not fill.tuning_roots:
        return "not_applicable"
    if fill.mode == "never":
        return "skipped"
    workload_key = require_string(fill.workload_key, "tuning workload key")
    scope = WorkloadFillScope(fill.route_id, workload_key)
    xla = fill.reads_tuning_phase
    if fill.mode == "auto" and tuning_store_populated(
        fill.store_path, fill.tuning_roots, xla=xla, scope=scope
    ):
        return "already_populated"
    store_env = {STORE_VARIABLE: str(fill.store_path)}
    fill_directory = parent_store.create_directory(Path(f"{fill.route_id}-fill"))
    with closing(parent_store.child_store(fill_directory)) as fill_store:
        _execute_tuning_fill(root, fill_store, fill)
    all_populated, needs_marker, empty_roots = _roots_choice_state(
        fill.store_path, fill.tuning_roots, xla=xla
    )
    if not all_populated:
        joined = ", ".join(sorted(empty_roots))
        raise BenchmarkError(
            "BENCH_TUNING_FILL_EMPTY",
            f"untimed tuning fill left declared tuning root(s) with zero saved choices: {joined}",
        )
    if fill.require_store_change_from_sha256 is not None and needs_marker:
        after_manifest = tuning_choices(fill.tuning_roots, store_env)
        after_sha = sha256_bytes(canonical_json_bytes(after_manifest))
        if after_sha == fill.require_store_change_from_sha256:
            raise BenchmarkError(
                "BENCH_TUNING_FILL_EMPTY",
                "untimed tuning fill did not change the tuning-store digest relative to the "
                "initial pre-fill store",
            )
    record_filled_workload(fill.store_path, fill.tuning_roots, xla=xla, scope=scope)
    return "completed"


__all__ = [
    "AttemptDispatchBinding",
    "TuningFillRequest",
    "WorkloadFillScope",
    "execute_plan_in_store",
    "planned_fill_status",
    "roots_populated",
    "route_workload_key",
    "run_tuning_fill",
    "scoped_tuning_environment",
    "summarize_choice_source",
    "training_workload_key",
    "tuning_store_populated",
]
