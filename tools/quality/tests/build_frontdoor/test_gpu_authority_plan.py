"""Which commands take the GPU authority: scopes by command, registry marks, limits and wiring."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from kamerton_build import (
    cli,
    execution,
    gpu_authority,
    gpu_routing,
    native_rows,
    process_environment,
)
from kamerton_build.gpu_authority import DECLARED, FREE, WHOLE, GpuAuthority, GpuPlan, Job, Lease
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import execution_resources, gate_registry
from kamerton_quality.gate_registry import QualityComponent, RegistryError, SourceBudgets

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    POLL_SECONDS,
    dispatch_native_plan,
    held_by_other,
    is_free,
    shared_lock,
)

OPTION_LIMIT = 90
GIVEN_LIMIT_SECONDS = 5
GIVEN_LIMIT_FRONT_DOOR = 12
ROW_LIMIT = 77


def test_should_run_the_front_door_option_only_when_the_verb_runs_commands() -> None:
    # Given: the front door's parser.
    parser = cli.parser()
    # When: the limit is given to test and to list.
    accepted = parser.parse_args(["test", "--gpu-time-limit", "90"])
    # Then: test takes it; list does not.
    assert accepted.gpu_time_limit == OPTION_LIMIT
    with pytest.raises(BuildError, match="unrecognized"):
        parser.parse_args(["list", "--gpu-time-limit", "90"])


def test_should_scope_each_command_when_a_split_row_is_routed() -> None:
    # Given: a split mixed row with a CPU test, a GPU test and a build both routes need.
    gates = {"build": [("make",)], "test": [("cpu-tests",), ("gpu-tests",)]}
    development = {
        "route": "mixed",
        "command_routes": {"build": ["both"], "test": ["cpu", "gpu"]},
    }
    # When: the scopes are taken for each route.
    scopes = {
        route: gpu_routing.routed_authority_scopes("row", gates, development, route)
        for route in ("cpu", "gpu", None, "mixed")
    }
    # Then: the CPU command is free, the GPU command and the shared build take the authority.
    assert scopes["cpu"] == {"build": {("make",): DECLARED}, "test": {("cpu-tests",): FREE}}
    assert scopes["gpu"] == {"build": {("make",): DECLARED}, "test": {("gpu-tests",): DECLARED}}
    assert (
        scopes[None]
        == scopes["mixed"]
        == {
            "build": {("make",): DECLARED},
            "test": {("cpu-tests",): FREE, ("gpu-tests",): DECLARED},
        }
    )


@pytest.mark.parametrize(
    ("development", "expected"),
    (
        pytest.param({"route": "gpu"}, WHOLE, id="gpu-row"),
        pytest.param({"route": "mixed"}, WHOLE, id="unsplit-mixed-row"),
        pytest.param({"route": "cpu"}, WHOLE, id="cpu-row-not-proven"),
        pytest.param({"route": "cpu", "proven_gpu_free": True}, FREE, id="cpu-row-proven"),
        pytest.param(None, WHOLE, id="no-development"),
    ),
)
def test_should_take_the_authority_only_when_an_unsplit_row_is_not_proven_gpu_free(
    development: dict[str, Any] | None, expected: str
) -> None:
    # Given: a row that does not say which of its commands use the GPU.
    gates = {"test": [("tests",)]}
    # When: its command's scope is taken.
    scopes = gpu_routing.routed_authority_scopes("row", gates, development, None)
    # Then: only a CPU row marked proven GPU-free runs without the authority.
    assert scopes == {"test": {("tests",): expected}}


def _registry_with(path: Path, engine: str, field: dict[str, Any]) -> Registry:
    repository(path)
    registry_file = path / "spec/quality-gates.json"
    document = json.loads(registry_file.read_text())
    row = next(item for item in document["components"] if item["component_id"] == engine)
    row["development"].update(field)
    registry_file.write_text(json.dumps(document))
    return Registry.load(path)


def test_should_reserve_the_device_when_the_registered_iree_tests_run() -> None:
    # Given: the real mixed IREE row, whose ordinary test command includes GPU tests and whose
    # standalone CPU test filters with -m "not rocm".
    registry = Registry.load(ROOT)
    row = registry.select(None, "python_iree")[0]
    # When: the build assigns authority scopes to its ordinary and CPU-routed commands.
    scopes = gpu_routing.routed_authority_scopes(
        "python_iree", row["gates"], row["development"], None
    )
    cpu_scopes = gpu_routing.routed_authority_scopes(
        "python_iree", row["gates"], row["development"], "cpu"
    )
    # Then: ordinary mode keeps the GPU authority, while --route cpu stays device-free.
    assert set(scopes["test"].values()) == {DECLARED}
    (cpu_test,) = (argv for argv in cpu_scopes["test"] if "not rocm" in argv)
    assert cpu_scopes["test"][cpu_test] == FREE
    assert set(scopes) == {"duplication", "format", "lint", "test", "typecheck"}
    for gate in ("duplication", "format", "lint", "typecheck"):
        assert set(scopes[gate].values()) == {FREE}


def test_should_reserve_the_device_selectively_when_routing_julia_commands() -> None:
    # Given: the mixed shipping row, including host bridge builds and Reactant device execution.
    registry = Registry.load(ROOT)
    row = registry.select(None, "julia")[0]
    # When: the build scopes its commands in their registered order and selects CPU gates.
    scopes = gpu_routing.routed_authority_scopes("julia", row["gates"], row["development"], None)
    cpu_gates = gpu_routing.routed_gates(row["gates"], row["development"], "cpu")
    cpu_tests = {tuple(argv) for argv in cpu_gates["test"]}
    # Then: the host-only bridge and every shipping host test remain device-free; standalone CPU
    # keeps the host tests and passes --cpu-only to reactant_host_runtests.jl.
    assert list(scopes["build"].values()) == [FREE, FREE, DECLARED]
    assert set(scopes["lint"].values()) == {FREE}
    assert "lint" in cpu_gates
    for entry in (
        "shared_runtests.jl",
        "reactant_host_runtests.jl",
        "calibrated/cpu_enzyme_runtests.jl",
        "reactant/runtests.jl",
    ):
        (command,) = (
            argv for argv in scopes["test"] if argv[-1] == f"src/julia/Kamerton/test/{entry}"
        )
        assert scopes["test"][command] == FREE
        expected_cpu = (*command, "--cpu-only") if entry == "reactant_host_runtests.jl" else command
        assert expected_cpu in cpu_tests
    (device,) = (argv for argv in scopes["test"] if argv[-1].endswith("/reactant/rocm_runtests.jl"))
    assert scopes["test"][device] == DECLARED
    assert device not in cpu_tests
    assert set(scopes["typecheck"].values()) == {FREE}
    assert set(scopes["format"].values()) == {FREE}
    assert set(scopes["duplication"].values()) == {FREE}


@pytest.mark.parametrize(
    ("route", "no_gpu", "expected_indices"),
    (
        pytest.param("cpu", False, (0, 1), id="cpu-route"),
        pytest.param("gpu", False, (0, 2), id="gpu-route"),
        pytest.param(None, False, (0, 1, 2), id="both-routes"),
        pytest.param(None, True, (0, 1), id="both-routes-without-gpu"),
    ),
)
def test_should_prepare_each_triton_cache_when_its_registered_tests_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str | None,
    no_gpu: bool,
    expected_indices: tuple[int, ...],
) -> None:
    # Given: either route needs the registered cache preparation, which never opens a device.
    row = Registry.load(ROOT).select(None, "python_triton")[0]
    tests = row["gates"]["test"]
    cache = "build/coverage/python_triton/triton-cache"
    assert list(tests[0]) == ["rm", "-rf", "--", cache]
    assert all(f"TRITON_CACHE_DIR={cache}" in command for command in tests[1:])
    gates = gpu_routing.routed_gates({"test": tests}, row["development"], route)
    scopes = gpu_routing.routed_authority_scopes(
        "python_triton", {"test": tests}, row["development"], route
    )
    component = QualityComponent(
        "python_triton", "interpreted", Path(row["path"]), gates, SourceBudgets(450, 80, 300, 10)
    )
    launched: list[tuple[str, ...]] = []

    def record_command(
        _root: Path, command: list[str], _inputs: object, _stem: Path, _lease: object = None
    ) -> int:
        launched.append(tuple(command))
        return 0

    monkeypatch.setattr(native_rows, "run_logged", record_command)
    options = execution.NativeOptions(
        no_gpu=no_gpu, scopes={("python_triton", "test"): scopes["test"]}
    )
    # When: the real row selector runs, replacing only subprocess execution with a recorder.
    passed, commands = native_rows.run_rows(
        repository(tmp_path), [component], options, {}, tmp_path / "logs"
    )
    # Then: either route keeps preparation before its tests; no-GPU skips only the physical test.
    assert passed
    assert launched == [tuple(tests[index]) for index in expected_indices]
    skipped = [
        command
        for command in commands
        if command.get("disposition") == gpu_authority.SKIPPED_NO_GPU
    ]
    assert len(skipped) == (1 if no_gpu else 0)


def test_should_report_the_mark_when_a_cpu_row_is_proven_gpu_free(tmp_path: Path) -> None:
    # Given: the registry, and the same registry with one CPU row marked.
    unmarked = Registry.load(ROOT).inventory(Registry.load(ROOT).select(None, "rust_educational"))
    registry = _registry_with(tmp_path, "rust_educational", {"proven_gpu_free": True})
    # When: the row is listed.
    marked = registry.inventory(registry.select(None, "rust_educational"))
    # Then: the mark is false until set, and true once set.
    assert unmarked[0]["proven_gpu_free"] is False
    assert marked[0]["proven_gpu_free"] is True


@pytest.mark.parametrize(
    ("engine", "value", "message"),
    (
        pytest.param("python_iree", True, "only a cpu row", id="mixed-row"),
        pytest.param("rust_educational", "yes", "true or absent", id="not-a-boolean"),
        pytest.param("rust_educational", False, "true or absent", id="false-written"),
    ),
)
def test_should_refuse_the_registry_when_the_gpu_free_mark_is_misplaced(
    tmp_path: Path, engine: str, value: object, message: str
) -> None:
    # Given: a mark on a row that is not CPU, or not a plain true.
    # When: the registry is loaded.
    # Then: it is refused by name.
    with pytest.raises(BuildError, match=message):
        _registry_with(tmp_path, engine, {"proven_gpu_free": value})


def test_should_give_only_the_gpu_command_a_lease_when_native_rows_run_under_the_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a row with a CPU test and a GPU test, and a plan that scopes them so.
    policy = tmp_path / "spec/development-verification.json"
    policy.parent.mkdir()
    policy.write_bytes((ROOT / "spec/development-verification.json").read_bytes())
    component = QualityComponent(
        "engine_a",
        "interpreted",
        Path("src/a"),
        {"test": (("cpu-tests",), ("gpu-tests",))},
        SourceBudgets(450, 80, 300, 10),
    )
    plan = GpuPlan(
        GpuAuthority(shared_lock(tmp_path), time_limit_seconds=5, poll_seconds=POLL_SECONDS),
        {("engine_a", "test"): {("cpu-tests",): FREE, ("gpu-tests",): DECLARED}},
    )
    leases: dict[str, Lease | None] = {}

    def run_logged(
        _root: Path, command: list[str], _inputs: object, _stem: Path, lease: Lease | None = None
    ) -> int:
        leases[command[0]] = lease
        return 0

    monkeypatch.setattr(native_rows, "run_logged", run_logged)
    registry = cast(Registry, SimpleNamespace(root=tmp_path))
    # When: the rows run.
    passed, _commands = native_rows.run_rows(
        registry, [component], execution.NativeOptions(gpu=plan), {}, tmp_path / "logs"
    )
    # Then: the CPU command ran without a lease; the GPU command had one, with the limit given.
    assert passed
    assert leases["cpu-tests"] is None
    gpu_lease = leases["gpu-tests"]
    assert gpu_lease is not None and gpu_lease.time_limit_seconds == GIVEN_LIMIT_SECONDS


def test_should_plan_scopes_from_the_rows_when_the_front_door_switch_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the switch names a lock file, and a CPU row proven GPU-free next to an unmarked one.
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    rows = tuple(
        {
            "component_id": name,
            "gates": {"test": [["tests"]]},
            "development": {"route": "cpu", **marks},
        }
        for name, marks in (("marked", {"proven_gpu_free": True}), ("unmarked", {}))
    )
    # When: post-reentry front-door dispatch plans the run for native execution.
    plan = dispatch_native_plan(monkeypatch, ["test", "--gpu-time-limit", "12"], rows)
    # Then: the marked row runs free, the unmarked one takes the authority, with the given limit.
    assert plan is not None and plan.authority.time_limit_seconds == GIVEN_LIMIT_FRONT_DOOR
    assert plan.scopes == {
        ("marked", "test"): {("tests",): FREE},
        ("unmarked", "test"): {("tests",): WHOLE},
    }


def test_should_plan_nothing_when_the_switch_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: no switch, and a command that runs tests.
    monkeypatch.delenv(gpu_authority.SWITCH, raising=False)
    # When: post-reentry front-door dispatch plans the run.
    plan = dispatch_native_plan(monkeypatch, ["test"])
    # Then: it plans no authority, so nothing changes for existing callers.
    assert plan is None


def test_should_refuse_the_run_when_the_switch_is_on_and_the_lock_file_is_already_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the switch is on and this process holds the lock file open, as a wrapper leaves it.
    lock = shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    # When: post-reentry front-door dispatch plans the run.
    # Then: it refuses before waiting for a lock it already holds.
    with held_by_other(lock), pytest.raises(BuildError, match=r"has .* open"):
        dispatch_native_plan(monkeypatch, ["build"])


def test_should_take_the_authority_for_a_known_gpu_user_when_the_row_says_cpu_and_is_marked() -> (
    None
):
    # Given: a row registered as CPU and marked proven GPU-free, whose test command is one that
    # the executor already knows uses the GPU (python_triton's ROCm-marked test row).
    gates = {"test": [("pytest", "-m", "rocm", "src/python/triton/tests")]}
    development = {"route": "cpu", "proven_gpu_free": True}
    # When: its scope is taken.
    scopes = gpu_routing.routed_authority_scopes("python_triton", gates, development, None)
    # Then: the mark does not free it.
    assert scopes == {"test": {("pytest", "-m", "rocm", "src/python/triton/tests"): WHOLE}}


@pytest.mark.parametrize(
    "mark",
    [pytest.param("cpu", id="cpu-only"), pytest.param("both_gpu_free", id="shared-gpu-free")],
)
def test_should_take_the_authority_for_a_gpu_user_when_a_command_is_marked_gpu_free(
    mark: str,
) -> None:
    # Given: a split row that wrongly declares the executor's known GPU user as GPU-free.
    gates = {"test": [("pytest", "-m", "rocm", "src/python/triton/tests"), ("other",)]}
    development = {"route": "mixed", "command_routes": {"test": [mark, "gpu"]}}
    # When: the scopes are taken.
    scopes = gpu_routing.routed_authority_scopes("python_triton", gates, development, None)
    # Then: the declared CPU command still takes the authority, the real GPU one is declared.
    assert scopes["test"][("pytest", "-m", "rocm", "src/python/triton/tests")] == WHOLE
    assert scopes["test"][("other",)] == DECLARED


def test_should_not_hand_a_command_the_scope_of_another_when_a_gate_is_reordered() -> None:
    # Given: a plan made for a gate whose commands were [cpu command, gpu command].
    gates = {"test": [("cpu-tests",), ("gpu-tests",)]}
    development = {"route": "mixed", "command_routes": {"test": ["cpu", "gpu"]}}
    plan = GpuPlan(
        GpuAuthority(Path("/unused")),
        {
            ("row", "test"): gpu_routing.routed_authority_scopes("row", gates, development, None)[
                "test"
            ]
        },
    )
    # When: the jobs are taken for the commands at swapped places, as after a reordering.
    swapped = [plan.job("row", "test", 0, ["gpu-tests"]), plan.job("row", "test", 1, ["cpu-tests"])]
    unknown = plan.job("row", "test", 2, ["new-tests"])
    # Then: each command keeps its own scope, and a command the plan does not know takes it.
    assert (swapped[0].scope, swapped[1].scope) == (DECLARED, FREE)
    assert unknown.scope == WHOLE


def test_should_carry_the_limit_of_the_row_when_the_registry_names_one(tmp_path: Path) -> None:
    # Given: a row with its own limit.
    rows = (
        {
            "component_id": "row",
            "gates": {"test": [["tests"]]},
            "development": {"route": "gpu", "gpu_time_limit_seconds": ROW_LIMIT},
        },
    )
    # When: the plan is made.
    plan = gpu_routing.gpu_plan(rows, "test", None, GpuAuthority(shared_lock(tmp_path)))
    # Then: the job carries the row's limit.
    assert plan.job("row", "test", 0, ["tests"]).limit_seconds == ROW_LIMIT


@pytest.mark.parametrize(
    "value",
    (
        pytest.param(0, id="zero"),
        pytest.param(-5, id="negative"),
        pytest.param("long", id="text"),
        pytest.param(True, id="boolean"),
    ),
)
def test_should_refuse_the_registry_when_a_row_limit_is_not_a_positive_finite_number(
    tmp_path: Path, value: object
) -> None:
    # Given: a row limit that is not a positive finite number.
    # When: the registry is loaded.
    # Then: it is refused by name.
    with pytest.raises(BuildError, match="gpu_time_limit_seconds"):
        _registry_with(tmp_path, "rust_educational", {"gpu_time_limit_seconds": value})


def test_should_run_a_real_command_with_the_lock_and_the_limit_when_native_rows_launch_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: the production launch path (native_rows.run_logged), a lease, and a dummy command
    # that reports whether it inherited the lock descriptor and then hangs.
    root = repository(tmp_path / "repo").root
    monkeypatch.setenv("PATH", os.environ["PATH"])
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, time_limit_seconds=1, poll_seconds=POLL_SECONDS)
    inspect = (
        "import os, sys, time\n"
        "descriptor = int(sys.argv[1])\n"
        "same = os.fstat(descriptor).st_ino == os.stat(sys.argv[2]).st_ino\n"
        "print('inherited', same, flush=True)\n"
        "time.sleep(600)\n"
    )

    def launch(lease: Lease | None) -> int:
        assert lease is not None
        argv = [sys.executable, "-c", inspect, str(lease.descriptor), str(lock)]
        return native_rows.run_logged(root, argv, {}, tmp_path / "log", lease)

    # When: it runs under the authority.
    code = authority.run(Job(DECLARED, "row:test:0", "dummy"), launch)
    # Then: it inherited the lock, was ended at its limit, and the lock is free afterwards.
    output = capfd.readouterr()
    assert "inherited True" in output.out
    assert code == execution_resources.TIME_LIMIT_EXIT
    assert "time limit of 1 seconds" in output.err
    assert is_free(lock)


def test_should_keep_the_switch_out_of_native_commands_when_the_front_door_builds_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the switch and a log are set for the front door.
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    monkeypatch.setenv(gpu_authority.LOG_SWITCH, str(tmp_path / "jobs.log"))
    # When: the closed environments of native commands are built.
    command_environment = execution.environment(root=tmp_path)
    gate_environment = native_rows.child_environment(tmp_path, {})
    # Then: neither contains either setting.
    for names in (command_environment, gate_environment):
        assert not process_environment.GPU_AUTHORITY_VARIABLES & set(names)


def test_should_hand_the_switch_to_the_reentered_host_when_the_front_door_dispatches_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the switch is set and the host is run through a recording subprocess.
    registry = repository(tmp_path / "repo")
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    seen: dict[str, str] = {}

    def fake_run(*_command: object, env: dict[str, str], **_keywords: object) -> SimpleNamespace:
        seen.update(env)
        envelope: dict[str, object] = {"data": {}, "errors": []}
        return SimpleNamespace(returncode=0, stdout=json.dumps(envelope))

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(execution, "_quality_python", lambda _root: Path(sys.executable))
    # When: the front door re-enters the host.
    execution.dispatch_quality_host(registry, ["test"])
    # Then: the host got the switch, and only the host.
    assert seen[gpu_authority.SWITCH] == os.environ[gpu_authority.SWITCH]


def _write_top_level_component_field(path: Path, component_id: str, field: dict[str, Any]) -> Path:
    repository(path)
    registry_file = path / "spec/quality-gates.json"
    document = json.loads(registry_file.read_text())
    row = next(item for item in document["components"] if item["component_id"] == component_id)
    row.update(field)
    registry_file.write_text(json.dumps(document))
    return path


def test_should_scope_marked_and_unmarked_shared_rows_when_gpu_plan_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a registry with one CPU shared component marked proven_gpu_free and another unmarked.
    _write_top_level_component_field(tmp_path, "quality_tools", {"proven_gpu_free": True})
    registry_file = tmp_path / "spec/quality-gates.json"
    document = json.loads(registry_file.read_text())
    canonical_row = next(
        item for item in document["components"] if item["component_id"] == "canonical_reference"
    )
    canonical_row.pop("proven_gpu_free", None)
    registry_file.write_text(json.dumps(document))
    registry = Registry.load(tmp_path)
    loaded = gate_registry.load_quality_components(tmp_path / "spec/quality-gates.json", tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    selected = registry.select(None, "python_jax")
    # When: post-reentry front-door dispatch plans GPU scopes across selected plus shared rows.
    plan = dispatch_native_plan(
        monkeypatch, ["check", "--engine", "python_jax"], selected, registry=registry
    )
    # Then: both loaders accept the mark; marked shared rows are FREE and unmarked stay WHOLE.
    assert plan is not None
    assert any(component.component_id == "quality_tools" for component in loaded)
    assert set(plan.scopes[("quality_tools", "test")].values()) == {FREE}
    assert set(plan.scopes[("canonical_reference", "test")].values()) == {WHOLE}
    assert set(plan.scopes[("hardware_limits_native", "test")].values()) == {WHOLE}


@pytest.mark.parametrize(
    ("component_id", "value", "message", "both_loaders"),
    (
        pytest.param("rust_educational", True, "inside development", True, id="engine-top-level"),
        pytest.param("quality_tools", False, "true or absent", True, id="shared-false"),
        pytest.param("quality_tools", "yes", "true or absent", True, id="shared-non-bool"),
        pytest.param("hardware_limits_native", True, "uses the GPU", False, id="shared-gpu-user"),
    ),
)
def test_should_refuse_shared_gpu_free_mark_when_misplaced_or_gpu_using(
    tmp_path: Path, component_id: str, value: object, message: str, both_loaders: bool
) -> None:
    # Given: a top-level proven_gpu_free mark that violates shared-component rules.
    _write_top_level_component_field(tmp_path, component_id, {"proven_gpu_free": value})
    # When: the quality registry (and stdlib loader where applicable) reads it.
    # Then: invalid placement, non-true values, and GPU-using shared components fail closed.
    if both_loaders:
        with pytest.raises(BuildError, match=message):
            Registry.load(tmp_path)
    with pytest.raises(RegistryError, match=message):
        gate_registry.load_quality_components(tmp_path / "spec/quality-gates.json", tmp_path)
