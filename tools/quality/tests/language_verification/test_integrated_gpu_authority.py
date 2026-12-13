"""Per-command GPU authority scoping inside integrated verification and coverage execution."""

from __future__ import annotations

import fcntl
import json
import os
import sys
import threading
from pathlib import Path

import pytest
from kamerton_build import gpu_authority, gpu_routing, process_environment
from kamerton_build.gpu_authority import DECLARED, FREE, WHOLE, GpuAuthority, GpuPlan, Lease
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import execution_resources, gate_registry, integrated_gpu_authority
from kamerton_quality.coverage_execution import (
    coverage_execution_commands,
    coverage_execution_parallel,
)
from kamerton_quality.execution_cancellation import CommandCancelledError, RunCancellation
from kamerton_quality.gate_execution import STOPPED_FAIL_FAST, GateRow
from kamerton_quality.gate_registry import APPROVED_BUDGETS, GateRecording, QualityComponent

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

pytestmark = pytest.mark.timing

ROOT = Path(__file__).resolve().parents[4]
POLL_SECONDS = 0.02
WAIT_TIMEOUT_SECONDS = 5.0
CUSTOM_LIMIT_SECONDS = 60.0
SHORTER_LIMIT_SECONDS = 10.0
LEASE_LIMIT_SECONDS = 30.0
CUSTOM_PRIORITY = 2
GPU_MISSING_EXIT = 3


def _shared_lock(directory: Path) -> Path:
    lock = directory / "gpu.lock"
    lock.touch()
    return lock


def _log_dir(directory: Path, name: str) -> Path:
    logs = directory / name
    logs.mkdir()
    return logs


def _is_free(lock: Path) -> bool:
    descriptor = os.open(lock, os.O_RDWR)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return True
    finally:
        os.close(descriptor)


def _probe_argv(lock: Path, record: Path) -> tuple[str, ...]:
    script = (
        "import fcntl, json, os, pathlib, sys\n"
        "lock = pathlib.Path(sys.argv[1])\n"
        "fd = os.open(lock, os.O_RDWR)\n"
        "try:\n"
        "    try:\n"
        "        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "        lock_held = False\n"
        "        fcntl.flock(fd, fcntl.LOCK_UN)\n"
        "    except BlockingIOError:\n"
        "        lock_held = True\n"
        "finally:\n"
        "    os.close(fd)\n"
        "payload = {\n"
        "    'lock_held': lock_held,\n"
        "    'authority_vars': sorted(k for k in os.environ if k.startswith('KAMERTON_GPU')),\n"
        "    'visibility': {k: os.environ.get(k) for k in ("
        "'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')},\n"
        "}\n"
        "pathlib.Path(sys.argv[2]).write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    return (sys.executable, "-c", script, str(lock), str(record))


def _authority(lock: Path) -> GpuAuthority:
    return GpuAuthority(lock, time_limit_seconds=LEASE_LIMIT_SECONDS, poll_seconds=POLL_SECONDS)


def _assert_free_and_gpu_observations(
    free_record: Path,
    gpu_record: Path,
    *,
    free_lock_held: bool,
    check_gpu_visibility: bool = True,
) -> None:
    free_obs = json.loads(free_record.read_text(encoding="utf-8"))
    gpu_obs = json.loads(gpu_record.read_text(encoding="utf-8"))
    assert free_obs["lock_held"] is free_lock_held
    assert free_obs["visibility"] == gpu_authority.HIDDEN_DEVICES
    assert free_obs["authority_vars"] == []
    assert gpu_obs["lock_held"] is True
    assert gpu_obs["authority_vars"] == []
    if check_gpu_visibility:
        assert all(value != "" for value in gpu_obs["visibility"].values())


def test_should_run_proven_free_gate_without_lock_while_gpu_is_busy_when_integrated_plan_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a held GPU lock, side-by-side execution, one FREE row, and one unmarked GPU row.
    lock = _shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    for name in gpu_authority.HIDDEN_DEVICES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAMERTON_SIDE_BY_SIDE_COMMANDS", "2")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    free_record = tmp_path / "free-gate.json"
    gpu_record = tmp_path / "gpu-gate.json"
    free_argv = _probe_argv(lock, free_record)
    gpu_argv = _probe_argv(lock, gpu_record)
    free_component = QualityComponent(
        "quality_tools",
        "interpreted",
        Path("tools/quality"),
        {"lint": (free_argv,)},
        APPROVED_BUDGETS,
    )
    gpu_component = QualityComponent(
        "cpp_hip", "compiled", Path("src/cpp/hip"), {"test": (gpu_argv,)}, APPROVED_BUDGETS
    )
    plan = GpuPlan(_authority(lock), {("quality_tools", "lint"): {free_argv: FREE}})
    holder = os.open(lock, os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)
    gpu_started_while_held = False
    outcome: list[bool] = []
    logs = _log_dir(tmp_path, "logs")

    def run_gates() -> None:
        with integrated_gpu_authority.using_plan(plan):
            outcome.append(
                gate_registry.run_registered_gates(
                    ROOT,
                    (free_component, gpu_component),
                    comparison_ref="main",
                    recording=GateRecording(logs),
                )
            )

    worker = threading.Thread(target=run_gates, daemon=True)
    try:
        # When: both rows run side by side while another holder keeps gpu.lock busy.
        worker.start()
        deadline = threading.Event()
        waited = 0.0
        while not free_record.exists() and waited < WAIT_TIMEOUT_SECONDS:
            deadline.wait(POLL_SECONDS)
            waited += POLL_SECONDS
        assert free_record.exists(), "FREE row blocked on held GPU lock"
        gpu_started_while_held = gpu_record.exists()
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
    worker.join(timeout=WAIT_TIMEOUT_SECONDS)
    # Then: FREE finished unlocked (devices hidden), while the GPU row waited and then locked.
    assert not worker.is_alive() and outcome == [True] and _is_free(lock)
    assert gpu_started_while_held is False
    _assert_free_and_gpu_observations(free_record, gpu_record, free_lock_held=True)


@pytest.mark.parametrize(
    ("component_id", "scope"),
    (
        pytest.param("julia", DECLARED, id="declared-gpu-command"),
        pytest.param("cpp_hip", WHOLE, id="unmarked-fail-closed-command"),
    ),
)
def test_should_hold_gpu_lock_only_for_gpu_or_unmarked_gate_when_integrated_plan_is_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    component_id: str,
    scope: str,
) -> None:
    # Given: an active integrated plan with one FREE row and one DECLARED or unmarked row.
    lock = _shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    for name in gpu_authority.HIDDEN_DEVICES:
        monkeypatch.delenv(name, raising=False)
    free_record = tmp_path / "free.json"
    gpu_record = tmp_path / "gpu.json"
    free_argv = _probe_argv(lock, free_record)
    gpu_argv = _probe_argv(lock, gpu_record)
    free_component = QualityComponent(
        "quality_tools",
        "interpreted",
        Path("tools/quality"),
        {"lint": (free_argv,)},
        APPROVED_BUDGETS,
    )
    gpu_component = QualityComponent(
        component_id, "interpreted", Path("src/python/jax"), {"test": (gpu_argv,)}, APPROVED_BUDGETS
    )
    scopes: dict[tuple[str, str], dict[tuple[str, ...], str]] = {
        ("quality_tools", "lint"): {free_argv: FREE},
    }
    if scope == DECLARED:
        scopes[(component_id, "test")] = {gpu_argv: DECLARED}
    plan = GpuPlan(_authority(lock), scopes)
    # When: both rows run sequentially through gate_registry under the active plan.
    with integrated_gpu_authority.using_plan(plan):
        passed_free = gate_registry.run_registered_gates(
            ROOT,
            (free_component,),
            comparison_ref="main",
            recording=GateRecording(_log_dir(tmp_path, "l1")),
        )
        passed_gpu = gate_registry.run_registered_gates(
            ROOT,
            (gpu_component,),
            comparison_ref="main",
            recording=GateRecording(_log_dir(tmp_path, "l2")),
        )
    # Then: FREE runs unlocked with hidden devices; GPU/unmarked holds the lock and releases it.
    assert passed_free is True and passed_gpu is True and _is_free(lock)
    _assert_free_and_gpu_observations(free_record, gpu_record, free_lock_held=False)


@pytest.mark.parametrize(
    ("command_id", "expected_scope"),
    (
        pytest.param("coverage_census", FREE, id="registry-free-census"),
        pytest.param("python_coverage_run", FREE, id="registry-free-canonical"),
        pytest.param("python_quality_coverage_run", FREE, id="registry-free-quality-tools"),
        pytest.param("python_harness_coverage_run", FREE, id="registry-free-smoke-harness"),
        pytest.param("python_jax_coverage_run", FREE, id="registry-free-jax-cpu-coverage"),
        pytest.param("cpp_coverage_test", DECLARED, id="declared-gpu-coverage"),
        pytest.param("rust_llvm_cov_json", DECLARED, id="rust-gpu-coverage"),
        pytest.param("unlisted_custom_coverage", WHOLE, id="unknown-coverage-fail-closed"),
    ),
)
def test_should_derive_coverage_scopes_from_registry_when_building_authority_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command_id: str,
    expected_scope: str,
) -> None:
    # Given: a real GPU plan built from spec/quality-gates.json and derived COV-001 scopes.
    lock = _shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    plan = integrated_gpu_authority.plan_from_environment(ROOT)
    assert plan is not None
    derived = integrated_gpu_authority.derive_coverage_scopes(ROOT, plan)
    command = {"id": command_id, "argv": [".venv/bin/python", "-m", "pytest"]}
    # When: coverage_job classifies the command with derived scopes vs no bound scopes.
    job = integrated_gpu_authority.coverage_job(command, coverage_scopes=derived)
    unbound = integrated_gpu_authority.coverage_job(command)
    # Then: scopes derive directly from registry marks and fail closed without bound scopes.
    assert job.scope == expected_scope
    assert job.label == f"coverage:{command_id}"
    expected_unbound = DECLARED if expected_scope == DECLARED else WHOLE
    assert unbound.scope == expected_unbound


def test_should_route_real_coverage_launch_command_through_authority_when_plan_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an active integrated_run over the real repository registry and two coverage commands.
    lock = _shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    for name in gpu_authority.HIDDEN_DEVICES:
        monkeypatch.delenv(name, raising=False)
    free_record = tmp_path / "cov-free.json"
    gpu_record = tmp_path / "cov-gpu.json"
    free_argv = _probe_argv(lock, free_record)
    gpu_argv = _probe_argv(lock, gpu_record)
    free_cmd: dict[str, object] = {"id": "coverage_census", "argv": list(free_argv)}
    gpu_cmd: dict[str, object] = {"id": "cpp_coverage_test", "argv": list(gpu_argv)}
    state = coverage_execution_commands._RunState(
        ROOT, coverage_execution_commands.default_coverage_paths(ROOT), dict(os.environ), False
    )

    def launch_cpp(
        _state: coverage_execution_commands._RunState,
        _command: dict[str, object] | object,
        argv: tuple[str, ...],
    ) -> tuple[tuple[str, ...], int]:
        return argv, execution_resources.run_forwarded(argv, cwd=ROOT, env=os.environ)

    # When: both commands launch through real coverage_execution_commands.launch_command.
    with integrated_gpu_authority.integrated_run(ROOT):
        _, free_rc = coverage_execution_commands.launch_command(
            state, free_cmd, require_environment=lambda _cmd: None, launch_cpp=launch_cpp
        )
        _, gpu_rc = coverage_execution_commands.launch_command(
            state, gpu_cmd, require_environment=lambda _cmd: None, launch_cpp=launch_cpp
        )
    # Then: registry-derived FREE ran unlocked with hidden devices, GPU ran locked, lock is free.
    assert free_rc == 0 and gpu_rc == 0 and _is_free(lock)
    _assert_free_and_gpu_observations(
        free_record, gpu_record, free_lock_held=False, check_gpu_visibility=False
    )


def test_should_refuse_inherited_lock_and_build_real_registry_plan_when_authority_is_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: KAMERTON_GPU_AUTHORITY unset, then set to a real lock file.
    monkeypatch.delenv(gpu_authority.SWITCH, raising=False)
    assert integrated_gpu_authority.plan_from_environment(ROOT) is None
    lock = _shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    # When: plan_from_environment loads the repository registry without holding the lock.
    plan = integrated_gpu_authority.plan_from_environment(
        ROOT, time_limit_seconds=CUSTOM_LIMIT_SECONDS, priority=CUSTOM_PRIORITY
    )
    # Then: the plan carries the exact routed scopes and refuses once the lock file is open.
    assert plan is not None
    assert plan.authority.time_limit_seconds == CUSTOM_LIMIT_SECONDS
    assert plan.authority.priority == CUSTOM_PRIORITY
    registry = Registry.load(ROOT)
    expected = gpu_routing.plan_scopes(
        registry.rows_with_shared(registry.select(None, None)), "check", None
    )
    assert plan.scopes == expected
    held = os.open(lock, os.O_RDWR)
    try:
        with pytest.raises(BuildError, match=r"has .* open"):
            integrated_gpu_authority.plan_from_environment(ROOT)
    finally:
        os.close(held)


def test_should_cancel_waiting_gate_and_coverage_jobs_when_fail_fast_triggers(
    tmp_path: Path,
) -> None:
    # Given: a contended GPU lock held by another descriptor and a run cancellation triggered soon.
    lock = _shared_lock(tmp_path)
    plan = GpuPlan(_authority(lock), {})
    holder = os.open(lock, os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        gate_cancel = RunCancellation()
        timer1 = threading.Timer(0.1, gate_cancel.trigger)
        timer1.start()
        try:
            # When: a GPU gate row waits for the lock and fail-fast triggers cancellation.
            with integrated_gpu_authority.using_plan(plan):
                row = GateRow(
                    QualityComponent(
                        "cpp_hip",
                        "compiled",
                        Path("src/cpp/hip"),
                        {"test": (("true",),)},
                        APPROVED_BUDGETS,
                    ),
                    "test",
                    0,
                    ("true",),
                )
                launch = gate_registry._GateLaunch(("true",), {}, tmp_path / "g", None)
                observation = gate_registry._run_gate_command(ROOT, row, launch, gate_cancel)
        finally:
            timer1.cancel()
        # Then: the gate row stops cleanly with STOPPED_FAIL_FAST.
        assert observation["disposition"] == STOPPED_FAIL_FAST

        cov_cancel = RunCancellation()
        state = coverage_execution_commands._RunState(
            ROOT, coverage_execution_commands.default_coverage_paths(ROOT), {}, False
        )
        timer2 = threading.Timer(0.1, cov_cancel.trigger)
        timer2.start()
        try:
            with (
                integrated_gpu_authority.using_plan(plan),
                pytest.raises(CommandCancelledError),
            ):
                coverage_execution_parallel._launch_with_cancellation(
                    cov_cancel,
                    lambda _state, cmd: integrated_gpu_authority.run_coverage_command(
                        cmd,
                        lambda: ((), 0),
                        cancel=cov_cancel.event,
                    ),
                    state,
                    {"id": "cpp_coverage_test", "argv": ["ctest"]},
                )
        finally:
            timer2.cancel()
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)


def test_should_fail_loudly_without_gpu_lease_and_succeed_with_lease_when_command_needs_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a planted command that exits 3 whenever HIP_VISIBLE_DEVICES is masked empty.
    lock = _shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    needs_gpu = (
        str(fixture_executable("env")),
        "-u",
        "ATEN_CPU_CAPABILITY",
        sys.executable,
        "-c",
        (
            "import os, sys; "
            f"sys.exit(0 if os.environ.get('HIP_VISIBLE_DEVICES', '') != '' "
            f"else {GPU_MISSING_EXIT})"
        ),
    )
    free_row = GateRow(
        QualityComponent(
            "quality_tools",
            "interpreted",
            Path("tools/quality"),
            {"test": (needs_gpu,)},
            APPROVED_BUDGETS,
        ),
        "test",
        0,
        needs_gpu,
    )
    gpu_row = GateRow(
        QualityComponent(
            "cpp_hip", "compiled", Path("src/cpp/hip"), {"test": (needs_gpu,)}, APPROVED_BUDGETS
        ),
        "test",
        0,
        needs_gpu,
    )
    plan = GpuPlan(
        _authority(lock),
        {
            ("quality_tools", "test"): {needs_gpu: FREE},
            ("cpp_hip", "test"): {needs_gpu: DECLARED},
        },
    )
    # When: the command runs as FREE, directly unleased, and under a held DECLARED lease.
    with integrated_gpu_authority.using_plan(plan):
        free_rc = integrated_gpu_authority.run_gate_row(
            free_row, lambda: execution_resources.run_forwarded(needs_gpu, cwd=ROOT, env=os.environ)
        )
        unleased_rc = execution_resources.run_forwarded(needs_gpu, cwd=ROOT, env=os.environ)
        leased_rc = integrated_gpu_authority.run_gate_row(
            gpu_row, lambda: execution_resources.run_forwarded(needs_gpu, cwd=ROOT, env=os.environ)
        )
    # Then: FREE and unleased launches fail loudly (exit 3), while the leased launch succeeds.
    assert free_rc == GPU_MISSING_EXIT
    assert unleased_rc == GPU_MISSING_EXIT
    assert leased_rc == 0
    assert _is_free(lock)


def test_should_take_minimum_time_limit_between_route_and_lease_when_applying_launch(
    tmp_path: Path,
) -> None:
    # Given: an active GPU plan and a held lease with a 30s time limit.
    lock = _shared_lock(tmp_path)
    plan = GpuPlan(_authority(lock), {})
    descriptor = os.open(lock, os.O_RDWR)
    lease = Lease(descriptor, time_limit_seconds=LEASE_LIMIT_SECONDS)
    try:
        with integrated_gpu_authority.using_plan(plan):
            token = integrated_gpu_authority._LEASE.set(lease)
            try:
                # When: apply_to_launch combines route limits shorter, longer, and unset.
                _, shorter_env, shorter = integrated_gpu_authority.apply_to_launch(
                    ("true",),
                    {"PATH": "/usr/bin", gpu_authority.SWITCH: str(lock)},
                    execution_resources.StreamRoute(time_limit_seconds=SHORTER_LIMIT_SECONDS),
                )
                _, _, longer = integrated_gpu_authority.apply_to_launch(
                    ("true",),
                    {"PATH": "/usr/bin"},
                    execution_resources.StreamRoute(time_limit_seconds=CUSTOM_LIMIT_SECONDS),
                )
                _, _, unset = integrated_gpu_authority.apply_to_launch(
                    ("true",),
                    {"PATH": "/usr/bin"},
                    execution_resources.StreamRoute(),
                )
            finally:
                integrated_gpu_authority._LEASE.reset(token)
    finally:
        os.close(descriptor)
    # Then: the stricter limit always wins, authority vars are stripped, and lease attaches once.
    assert shorter.time_limit_seconds == SHORTER_LIMIT_SECONDS
    assert longer.time_limit_seconds == LEASE_LIMIT_SECONDS
    assert unset.time_limit_seconds == LEASE_LIMIT_SECONDS
    assert shorter.inherited_descriptors == (descriptor,)
    assert shorter.supervised is True
    assert not (process_environment.GPU_AUTHORITY_VARIABLES & set(shorter_env))
