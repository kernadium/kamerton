"""Run selected native gate rows side by side, each with its own log, reported in order."""

from __future__ import annotations

import importlib
import os
import signal
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout, suppress
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any

from . import (
    configure_reuse,
    gpu_authority,
    gpu_routing,
    gpu_slots,
    process_environment,
    shared_tools,
)
from .prerequisites import host_prerequisites
from .registry import BuildError, Registry

if TYPE_CHECKING:
    from kamerton_quality.execution_cancellation import RunCancellation
    from kamerton_quality.gate_execution import GateRow
    from kamerton_quality.gate_registry import QualityComponent

    from .execution import NativeOptions

SIGNAL_EXIT_BASE = 128
_INTERRUPTS = (signal.SIGINT, signal.SIGTERM)


def run_supervised_host_child(
    python: Path,
    root: Path,
    command: Sequence[str],
    child_env: Mapping[str, str],
) -> tuple[int, str]:
    """Supervise a re-entered quality host using stdlib only so system Python can call it."""
    sources = os.pathsep.join(
        str(root / folder)
        for folder in ("tools/quality/src", "tools/test-harness/src", "canonical-reference/src")
    )
    supervised_argv = [
        str(python),
        "-c",
        process_environment.SUPERVISOR_BOOTSTRAP,
        sources,
        "none",
        "-1",
        *command,
    ]
    env = {**child_env, process_environment.SUPERVISOR_PARENT_PID_ENV: str(os.getpid())}
    with subprocess.Popen(
        supervised_argv,
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        start_new_session=True,
    ) as process:
        on_main = threading.current_thread() is threading.main_thread()

        def stop(number: int, _frame: FrameType | None) -> None:
            with suppress(ProcessLookupError):
                process.send_signal(signal.SIGTERM)
            if number == signal.SIGINT:
                raise KeyboardInterrupt
            raise SystemExit(SIGNAL_EXIT_BASE + number)

        previous = (
            {number: signal.signal(number, stop) for number in _INTERRUPTS} if on_main else {}
        )
        try:
            stdout, _ = process.communicate()
            return process.returncode, stdout
        except BaseException:
            with suppress(ProcessLookupError):
                process.send_signal(signal.SIGTERM)
            process.wait()
            raise
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)


def child_environment(
    root: Path, inputs: Mapping[str, str], *, slot: int | None = None
) -> dict[str, str]:
    """The closed environment one native gate runs in, with worktree/slot cache isolation."""
    execution = importlib.import_module("kamerton_build.execution")
    child: dict[str, str] = execution.environment(root=root)
    child.update(process_environment.isolated_cache_environment(root, slot=slot, create=False))
    child.update(inputs)
    return child


def run_logged(
    root: Path,
    argv: list[str],
    inputs: Mapping[str, str],
    log_stem: Path,
    lease: gpu_authority.Lease | None = None,
) -> int:
    """Run one native gate: printed for replay, forwarded and copied into its own log.

    A command holding the GPU authority inherits its lock and is ended at its time limit.
    """
    execution = importlib.import_module("kamerton_build.execution")
    child = child_environment(root, inputs, slot=None if lease is None else lease.slot)
    argv, triton_cache = process_environment.prepare_native_launch(root, argv, child)
    execution.print_command(argv, child)
    forwarder = importlib.import_module("kamerton_quality.execution_resources")
    route = (
        None
        if lease is None
        else forwarder.StreamRoute(
            time_limit_seconds=lease.time_limit_seconds, inherited_descriptors=lease.descriptors
        )
    )
    try:
        return int(
            forwarder.run_forwarded(argv, cwd=root, env=child, log_stem=log_stem, route=route)
        )
    finally:
        process_environment.remove_per_run_triton_cache(triton_cache)


def run_row_reusing_configuration(
    root: Path,
    argv: list[str],
    inputs: Mapping[str, str],
    log_stem: Path,
    lease: gpu_authority.Lease | None = None,
) -> int:
    """Run one row; a fresh C++ configure is skipped while its tree's inputs are unchanged.

    The skipped configure needs no fresh one: the tree keeps the record its last fresh configure
    wrote, and reuse is refused for any changed input (configure_reuse), so a changed compiler,
    flag, toolchain, SDK or CMake file always configures fresh. The row is judged, run and recorded
    with one environment, which has the cache folders of the GPU slot that this run holds."""
    if configure_reuse.configure_roots(root, argv) is None:
        return run_logged(root, argv, inputs, log_stem, lease)
    child = child_environment(root, inputs, slot=None if lease is None else lease.slot)
    refusal = configure_reuse.reuse_refusal(root, argv, child)
    if refusal is None:
        build = argv[argv.index("-B") + 1]
        message = f"configuration reused: no input of {build} changed since its fresh configure\n"
        print(message, end="", file=sys.stderr)
        log_stem.with_name(f"{log_stem.name}.stdout.log").write_text(message, encoding="utf-8")
        return 0
    print(f"fresh configure: {refusal}", file=sys.stderr)
    configure_reuse.forget(root, argv)
    # The mapping is complete: neither run_logged nor the runner below it adds anything.
    code = run_logged(root, argv, child, log_stem, lease)
    if code == 0:
        configure_reuse.record_fresh_configure(root, argv, child)
    return code


def _row_inputs(
    root: Path,
    argv: Sequence[str],
    cargo_inputs: Mapping[str, str],
) -> dict[str, str]:
    """A row's extra child inputs: Cargo's for Cargo, shared depot for Julia, browser for WASM."""
    inputs = dict(cargo_inputs) if "cargo" in argv else {}
    if "julia" in argv:
        inputs.update(shared_tools.julia_row_inputs(root, argv))
    if any("check-browser.mjs" in argument for argument in argv):
        inputs.update(host_prerequisites.browser_row_inputs(os.environ))
    return inputs


def rust_optimized_test_scratch(components: Sequence[QualityComponent], logs: Path) -> Path | None:
    """Give ordered qualification rows one fresh scratch, never a previous invocation's."""
    if not any(
        component.component_id == "rust_optimized" and "test" in component.gates
        for component in components
    ):
        return None
    scratch = logs / "rust-optimized-tmp"
    scratch.mkdir()
    return scratch.resolve()


@contextmanager
def ending_commands_on_interrupt(active: bool) -> Iterator[None]:
    """While active, SIGINT or SIGTERM ends every running supervised command tree.

    Supervised commands (GPU-authority and --fail-fast) lead their own sessions, so a terminal
    interrupt does not reach them; this ends them (and what they started) and stops waiting jobs.
    """
    if not active or threading.current_thread() is not threading.main_thread():
        yield
        return
    gpu_authority.INTERRUPTED.clear()
    fail_fast = importlib.import_module("kamerton_quality.fail_fast")
    with fail_fast.ending_commands_on_interrupt(True, on_interrupt=gpu_authority.INTERRUPTED.set):
        yield


def refuse_after_interrupt(options: NativeOptions) -> None:
    """With supervision active, no command starts once the front door has been interrupted."""
    if (options.gpu is not None or options.fail_fast) and gpu_authority.INTERRUPTED.is_set():
        raise BuildError("Interrupted before the command started.", 130)


def _row_scope(options: NativeOptions, row: GateRow) -> str:
    """How the row's command relates to the GPU authority: the plan's, the mode's, or whole."""
    if options.gpu is not None:
        job = options.gpu.job(row.component.component_id, row.gate, row.index, row.argv)
        return job.scope
    listed = (options.scopes or {}).get((row.component.component_id, row.gate), {})
    return listed.get(tuple(row.argv), gpu_authority.WHOLE)


def _row_command(root: Path, row: GateRow, options: NativeOptions) -> list[str]:
    """The argv one row launches: duplication names its change base, Rust rows are source-bound."""
    command = list(row.argv)
    if row.gate == "duplication":
        gates = importlib.import_module("kamerton_quality.gate_registry")
        command.extend(("--comparison-ref", gates.require_comparison_ref(options.comparison_ref)))
    if row.gate in {"build", "test"}:
        source = importlib.import_module("kamerton_build.adapters.rust_source_build")
        command = source.bound_build_argv(root, row.component.component_id, command, gate=row.gate)
    return command


def _require_dotnet_inputs(root: Path, selected: Sequence[QualityComponent]) -> None:
    """The normal .NET build enforces the same closed resource membership as replay."""
    targets = sorted(
        {
            command[2]
            for component in selected
            if component.component_id.startswith("dotnet_")
            for gate, commands in component.gates.items()
            if gate in {"build", "test"}
            for command in commands
            if tuple(command[:2]) in {("dotnet", "build"), ("dotnet", "test")}
        }
    )
    importlib.import_module("kamerton_build.adapters.dotnet").require_dotnet_inputs(root, targets)


def partial_summary(
    selected: Sequence[QualityComponent],
    commands: Sequence[Mapping[str, Any]],
    *,
    skipped_gates: Sequence[str] = (),
) -> dict[str, Any]:
    """What a run left out: the skipped commands, and the gates none of whose commands ran.

    A skipped command is not a pass. A run that skipped any command or gate is partial, and a gate
    whose commands were all skipped is reported as not run, never as passed.
    """
    skipped = [
        dict(command)
        for command in commands
        if command.get("disposition") in gpu_authority.SKIPPED_DISPOSITIONS
    ]
    counts = {
        (component.component_id, gate): len(rows)
        for component in selected
        for gate, rows in component.gates.items()
    }
    skipped_per_gate = Counter((str(entry["component"]), str(entry["gate"])) for entry in skipped)
    not_run = sorted(
        {
            *(
                f"{component_id}:{gate}"
                for (component_id, gate), count in skipped_per_gate.items()
                if count == counts.get((component_id, gate))
            ),
            *skipped_gates,
        }
    )
    return {
        "partial": bool(skipped or not_run),
        "skipped_commands": skipped,
        "gates_not_run": not_run,
    }


def _active_dotnet_components(
    selected: Sequence[QualityComponent], command_filter: gpu_routing.GpuCommandFilter
) -> list[QualityComponent]:
    active: list[QualityComponent] = []
    for component in selected:
        if not component.component_id.startswith("dotnet_"):
            continue
        nonempty = {
            gate: kept
            for gate, commands in component.gates.items()
            if gate in {"build", "test"}
            and (
                kept := tuple(
                    argv
                    for argv in commands
                    if command_filter.will_run(component.component_id, gate, argv)
                )
            )
        }
        if nonempty:
            active.append(
                type(component)(
                    component.component_id,
                    component.kind,
                    component.path,
                    nonempty,
                    component.source_budgets,
                )
            )
    return active


def _active_rust_scratch(
    selected: Sequence[QualityComponent],
    logs: Path,
    command_filter: gpu_routing.GpuCommandFilter,
) -> Path | None:
    runs = any(
        component.component_id == "rust_optimized"
        and any(
            command_filter.will_run("rust_optimized", "test", argv)
            for argv in component.gates.get("test", ())
        )
        for component in selected
    )
    return rust_optimized_test_scratch(selected, logs) if runs else None


def _launch_native_row(
    options: NativeOptions,
    row: GateRow,
    launch: Callable[[gpu_authority.Lease | None], int],
    cancel: RunCancellation | None,
    *,
    job_override: gpu_authority.Job | None = None,
) -> tuple[int | None, bool, gpu_authority.Lease | None]:
    """Run one row under GPU authority and lane coordinator; return (exit, stopped, lease)."""
    if cancel is not None and cancel.cancelled:
        return None, True, None
    cancellation = importlib.import_module("kamerton_quality.execution_cancellation")
    concurrency = importlib.import_module("kamerton_quality.machine_concurrency")
    resources = importlib.import_module("kamerton_quality.resource_classification")
    exclusive = resources.is_timing_exclusive_gate(row.component.component_id, row.gate, row.argv)
    cancel_event = None if cancel is None else cancel.event
    lease: gpu_authority.Lease | None = None
    try:
        if options.gpu is None or options.no_gpu:
            with concurrency.acquire_active(exclusive=exclusive, cancel=cancel_event):
                observed = int(launch(None))
        else:
            job = job_override or options.gpu.job(
                row.component.component_id, row.gate, row.index, row.argv
            )
            observed, lease = gpu_routing.run_native_gpu_job(
                options.gpu.authority,
                job,
                launch,
                exclusive_timing=exclusive,
                cancel=cancel_event,
            )
    except (gpu_authority.GpuWaitCancelledError, cancellation.CommandCancelledError):
        return None, True, None
    return observed, bool(cancel is not None and cancel.last_stopped_in_flight), lease


def early_stop_summary(commands: Sequence[Mapping[str, Any]]) -> dict[str, object] | None:
    """Summarize the causal failing row and unrun row count for a --fail-fast native run."""
    fail_fast = importlib.import_module("kamerton_quality.fail_fast")
    stopped_count = sum(
        1 for entry in commands if entry.get("disposition") == fail_fast.STOPPED_FAIL_FAST
    )
    if not stopped_count:
        return None
    seen_per_gate: Counter[tuple[str, str]] = Counter()
    first_failed: str | None = None
    for entry in commands:
        key = (str(entry["component"]), str(entry["gate"]))
        index = seen_per_gate[key]
        seen_per_gate[key] = index + 1
        disposition = entry.get("disposition")
        if (
            disposition == fail_fast.STOPPED_FAIL_FAST
            or disposition in gpu_authority.SKIPPED_DISPOSITIONS
        ):
            continue
        if first_failed is None and entry.get("observed_exit") != 0:
            first_failed = f"{key[0]}:{key[1]}:{index}"
    return dict(fail_fast.early_stop_document(first_failed or "unknown", stopped_count))


def _prepare_row_inputs(
    root: Path,
    row: GateRow,
    options: NativeOptions,
    cargo_inputs: Mapping[str, str],
    scratch: Path | None,
) -> dict[str, str]:
    inputs = _row_inputs(root, row.argv, cargo_inputs)
    scope = _row_scope(options, row)
    if gpu_authority.hides_devices(
        scope,
        no_gpu=options.no_gpu,
        authority_on=options.gpu is not None,
        gpu_only=options.gpu_only,
    ):
        inputs.update(gpu_authority.HIDDEN_DEVICES)
    if scratch is not None and (row.component.component_id, row.gate) == ("rust_optimized", "test"):
        inputs["TMPDIR"] = scratch.as_posix()
    return inputs


@contextmanager
def _native_lane_scope(options: NativeOptions) -> Iterator[None]:
    concurrency = importlib.import_module("kamerton_quality.machine_concurrency")
    gpu_lock = None if options.gpu is None else options.gpu.authority.lock_path
    max_slots = None if options.gpu is None else getattr(options.gpu.authority, "max_slots", 1)
    coordinator = concurrency.active_coordinator() or concurrency.default_coordinator(gpu_lock)
    with (
        redirect_stdout(sys.stderr),
        ending_commands_on_interrupt(options.gpu is not None or options.fail_fast),
        gpu_slots.using_max_slots(max_slots),
        concurrency.using_coordinator(coordinator),
    ):
        yield


def _execute_native_row(
    registry: Registry,
    row: GateRow,
    options: NativeOptions,
    inputs: Mapping[str, str],
    context: tuple[list[str], Path, RunCancellation | None, str],
) -> tuple[dict[str, Any], bool]:
    command, stem, cancel, stopped_disposition = context
    judged = importlib.import_module("kamerton_quality.no_tests_run").judged_exit
    observed, stopped, lease = _launch_native_row(
        options,
        row,
        lambda held: run_row_reusing_configuration(registry.root, command, inputs, stem, held),
        cancel,
    )
    if stopped:
        return gpu_routing.stopped_row_observation(
            registry.root, row, observed, stopped_disposition
        ), (observed is not None)
    assert observed is not None
    observed = int(judged(row.gate, row.argv, observed, stem))
    observation: dict[str, Any] = {"observed_exit": observed}
    cancelled = gpu_authority.INTERRUPTED.is_set() or (cancel is not None and cancel.cancelled)
    if (
        options.gpu is not None
        and lease is not None
        and gpu_slots.should_rerun_solo(
            lease.mode, overlapped=lease.overlapped, observed_exit=observed, cancelled=cancelled
        )
    ):
        identity = (row.component.component_id, row.gate, row.index)
        solo_inputs = gpu_routing.prepare_native_solo_state(
            registry.root, command, inputs, stem.parent, identity
        )

        def rerun(solo_job: gpu_authority.Job, solo_stem: Path) -> tuple[int | None, bool]:
            code, solo_stopped, _ = _launch_native_row(
                options,
                row,
                lambda held: run_row_reusing_configuration(
                    registry.root, command, solo_inputs, solo_stem, held
                ),
                cancel,
                job_override=solo_job,
            )
            if solo_stopped or code is None:
                return code, solo_stopped
            return int(judged(row.gate, row.argv, code, solo_stem)), False

        observation, solo_stopped, solo_exit = gpu_routing.run_native_overlap_recovery(
            options.gpu.job(*identity, row.argv), observed, stem, rerun
        )
        if solo_stopped:
            return gpu_routing.stopped_row_observation(
                registry.root, row, solo_exit, stopped_disposition
            ), True
        assert solo_exit is not None
        observed = solo_exit
    importlib.import_module("kamerton_build.dotnet_stamp").after_row(registry.root, row, observed)
    return observation, True


def run_rows(
    registry: Registry,
    selected: list[QualityComponent],
    options: NativeOptions,
    cargo_inputs: Mapping[str, str],
    logs: Path,
) -> tuple[bool, list[dict[str, Any]]]:
    """Run the selected rows side by side; report the launched ones in registry order."""
    refactoring = importlib.import_module("kamerton_quality.language_verification.refactoring")
    selected = list(refactoring.ordinary_components(registry.root, selected))
    command_filter = options.command_filter()
    _require_dotnet_inputs(registry.root, _active_dotnet_components(selected, command_filter))
    executor = importlib.import_module("kamerton_quality.gate_execution")
    cancel = (
        importlib.import_module("kamerton_quality.execution_cancellation").RunCancellation()
        if options.fail_fast
        else None
    )
    launched: dict[tuple[str, str, int], list[str]] = {}
    commands: list[dict[str, Any]] = []
    scratch = _active_rust_scratch(selected, logs, command_filter)

    def execute(row: GateRow) -> dict[str, Any]:
        refuse_after_interrupt(options)
        identity = (row.component.component_id, row.gate, row.index)
        disposition = command_filter.skip_disposition(identity[0], identity[1], row.argv)
        if disposition is not None:
            return {"observed_exit": None, "disposition": disposition}
        command = _row_command(registry.root, row, options)
        inputs = _prepare_row_inputs(registry.root, row, options, cargo_inputs, scratch)
        stem = logs / ".".join(map(str, identity))
        observation, did_launch = _execute_native_row(
            registry, row, options, inputs, (command, stem, cancel, executor.STOPPED_FAIL_FAST)
        )
        if did_launch:
            launched[identity] = command
        return observation

    def observe(row: GateRow, observation: Mapping[str, object]) -> None:
        record = gpu_routing.native_command_record(
            row, observation, launched, executor.STOPPED_FAIL_FAST
        )
        if record is not None:
            commands.append(record)

    with _native_lane_scope(options):
        passed = executor.run_families(
            selected,
            execute,
            observe=observe,
            skip_disposition=lambda row: command_filter.skip_disposition(
                row.component.component_id, row.gate, row.argv
            ),
            fail_fast=cancel if cancel is not None else False,
        )
    return bool(passed), commands
