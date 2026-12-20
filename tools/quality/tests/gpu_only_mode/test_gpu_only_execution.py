"""End-to-end native execution proofs for --gpu-only mode across split, unmarked, and CPU rows."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from kamerton_build import (
    changed_components,
    execution,
    gpu_authority,
    gpu_routing,
    native_rows,
    shared_tools,
)
from kamerton_build.gpu_authority import (
    DECLARED,
    FREE,
    SKIPPED_GPU_ONLY,
    SKIPPED_NO_GPU,
    GpuPlan,
    Job,
)
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import gate_execution
from kamerton_quality.coverage_rust import coverage_rust_environment
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets

from tools.quality.tests.build_frontdoor.build_frontdoor_support import repository

_PYTHON_GPU_ONLY_LAUNCHED = 4
_PYTHON_GPU_ONLY_SKIPPED = 14
_TRITON_CACHE = "build/coverage/python_triton/triton-cache"


class _RecordingAuthority:
    """Substitute authority that records every locked job and runs commands inline."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self.jobs: list[Job] = []

    def run(self, job: Job, command: Callable[[object], int]) -> int:
        if job.scope != FREE:
            self.jobs.append(job)
        return command(None)


def _registry_with_proven_dotnet(path: Path, *, unmark_smoke_harness: bool = False) -> Registry:
    repository(path)
    registry_path = path / "spec/quality-gates.json"
    document = json.loads(registry_path.read_text())
    for row in document["components"]:
        if row["component_id"] in {"dotnet_educational", "dotnet_optimized"}:
            row["development"]["proven_gpu_free"] = True
        elif unmark_smoke_harness and row["component_id"] == "smoke_harness":
            row.pop("proven_gpu_free", None)
    registry_path.write_text(json.dumps(document))
    return Registry.load(path)


def _stub_native_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    global_calls: list[str] | None = None,
    changed: set[str] | None = None,
) -> list[tuple[list[str], dict[str, str]]]:
    launched: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)

    def fake_global(_root: Path, comparison_ref: str | None = None) -> bool:
        if global_calls is not None:
            global_calls.append(str(comparison_ref))
        return True

    monkeypatch.setattr(execution, "_global_checks", fake_global)
    monkeypatch.setattr(changed_components, "changed_shared", lambda *_args: set(changed or set()))
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(shared_tools, "julia_row_inputs", lambda *_args: {})
    bootstrap = importlib.import_module("kamerton_quality.bootstrap")
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: None)

    def capture(
        _root: Path,
        command: list[str],
        inputs: dict[str, str],
        _stem: Path,
        _lease: object = None,
    ) -> int:
        launched.append((list(command), dict(inputs)))
        return 0

    monkeypatch.setattr(native_rows, "run_logged", capture)
    return launched


def _stub_dotnet_inputs(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    dotnet_inputs = importlib.import_module(
        "kamerton_benchmark.compiler_inputs.dotnet_source_inputs"
    )
    checked: list[object] = []
    monkeypatch.setattr(dotnet_inputs, "dotnet_project_inputs", lambda *args: checked.append(args))
    monkeypatch.setattr(dotnet_inputs, "dotnet_solution_inputs", lambda *args: checked.append(args))
    return checked


def test_should_run_only_gpu_commands_and_shared_prep_when_python_family_uses_gpu_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the real python family (three split mixed rows) and stubbed native child execution.
    registry = repository(tmp_path)
    global_calls: list[str] = []
    launched = _stub_native_dependencies(monkeypatch, global_calls=global_calls)
    # When: scoped check runs with --gpu-only.
    result = execution.native(
        registry,
        registry.select("python", None),
        "check",
        None,
        execution.NativeOptions("fixture-base", gpu_only=True),
    )
    # Then: global checks are omitted, exactly 3 GPU tests + Triton cache prep run, 14 skip.
    assert global_calls == []
    assert result["partial"] is True
    assert result["gpu_mode"] == "gpu_only"
    assert "global_checks" in result["gates_not_run"]
    assert len(launched) == _PYTHON_GPU_ONLY_LAUNCHED
    by_command = {tuple(argv): inputs for argv, inputs in launched}
    iree_cmd = next(argv for argv in by_command if argv[-1] == "src/python/iree/tests")
    jax_cmd = next(argv for argv in by_command if "JAX_PLATFORMS=rocm" in argv)
    triton_prep = ("rm", "-rf", "--", _TRITON_CACHE)
    triton_gpu = tuple(registry.select(None, "python_triton")[0]["gates"]["test"][2])
    assert triton_prep in by_command
    assert triton_gpu in by_command
    assert "rocm" in triton_gpu
    assert "not rocm" not in triton_gpu
    assert [
        tuple(argv) for argv, _inputs in launched if tuple(argv) in {triton_prep, triton_gpu}
    ] == [
        triton_prep,
        triton_gpu,
    ]
    for gpu_cmd in (iree_cmd, jax_cmd, triton_gpu):
        assert all(name not in by_command[gpu_cmd] for name in gpu_authority.HIDDEN_DEVICES)
    assert all(by_command[triton_prep].get(name) == "" for name in gpu_authority.HIDDEN_DEVICES)
    assert len(result["skipped_commands"]) == _PYTHON_GPU_ONLY_SKIPPED
    assert all(row["disposition"] == SKIPPED_GPU_ONLY for row in result["skipped_commands"])
    assert all(row["observed_exit"] is None for row in result["skipped_commands"])
    stderr = capsys.readouterr().err
    assert "PARTIAL RUN (--gpu-only): 4 command(s) ran, 14 GPU-free command(s) skipped" in stderr


def test_should_take_the_authority_only_for_gpu_commands_when_gpu_only_runs_with_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: python_triton's test gate under --gpu-only with a recording GPU authority.
    registry = repository(tmp_path)
    launched = _stub_native_dependencies(monkeypatch)
    rows = registry.select(None, "python_triton")
    authority = _RecordingAuthority(tmp_path / "gpu.lock")
    plan = GpuPlan(
        cast("gpu_authority.GpuAuthority", authority),
        gpu_routing.plan_scopes(rows, "test", None),
    )
    # When: test runs with both --gpu-only and the GPU authority.
    result = execution.native(
        registry, rows, "test", None, execution.NativeOptions(gpu=plan, gpu_only=True)
    )
    # Then: cache prep runs hidden without the lock, CPU test skips, ROCm test takes the lock.
    assert [argv for argv, _inputs in launched] == [
        ["rm", "-rf", "--", _TRITON_CACHE],
        list(rows[0]["gates"]["test"][2]),
    ]
    assert all(launched[0][1].get(name) == "" for name in gpu_authority.HIDDEN_DEVICES)
    assert all(name not in launched[1][1] for name in gpu_authority.HIDDEN_DEVICES)
    assert len(authority.jobs) == 1
    assert authority.jobs[0].scope == DECLARED
    assert len(result["skipped_commands"]) == 1
    assert result["skipped_commands"][0]["disposition"] == SKIPPED_GPU_ONLY


@pytest.mark.parametrize(
    ("verb", "comparison_ref"),
    [
        pytest.param("check", "fixture-base", id="check-zero-gpu"),
        pytest.param("test", None, id="test-zero-gpu"),
    ],
)
def test_should_complete_cleanly_when_gpu_only_selects_a_proven_gpu_free_family(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verb: str,
    comparison_ref: str | None,
) -> None:
    # Given: a registry where both .NET components are marked proven_gpu_free and an authority.
    registry = _registry_with_proven_dotnet(tmp_path)
    launched = _stub_native_dependencies(monkeypatch)
    rows = registry.select("dotnet", None)
    authority = _RecordingAuthority(tmp_path / "gpu.lock")
    plan = GpuPlan(
        cast("gpu_authority.GpuAuthority", authority),
        gpu_routing.plan_scopes(rows, verb, None),
    )
    checked_dotnet = _stub_dotnet_inputs(monkeypatch)
    # When: --gpu-only runs on the proven GPU-free family.
    result = execution.native(
        registry,
        rows,
        verb,
        None,
        execution.NativeOptions(comparison_ref, gpu=plan, gpu_only=True),
    )
    # Then: 0 commands launch, 0 GPU locks are acquired, and every command is reported skipped.
    expected_count = sum(
        len(commands)
        for row in rows
        for commands in gpu_routing.registered_gates(row["gates"], verb).values()
    )
    assert launched == []
    assert authority.jobs == []
    assert checked_dotnet == []
    assert result["partial"] is True
    assert result["gpu_mode"] == "gpu_only"
    assert len(result["skipped_commands"]) == expected_count
    assert all(row["disposition"] == SKIPPED_GPU_ONLY for row in result["skipped_commands"])
    assert ("global_checks" in result["gates_not_run"]) is (verb == "check")
    assert f"PARTIAL RUN (--gpu-only): 0 command(s) ran, {expected_count} GPU-free" in (
        capsys.readouterr().err
    )


def test_should_run_all_unmarked_commands_and_mark_check_partial_when_family_has_no_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: rust_burn, whose rows are unmarked (WHOLE) in spec/quality-gates.json.
    registry = repository(tmp_path)
    global_calls: list[str] = []
    launched = _stub_native_dependencies(monkeypatch, global_calls=global_calls)
    rows = registry.select(None, "rust_burn")
    # When: check --gpu-only and test --gpu-only run on rust_burn.
    check_result = execution.native(
        registry, rows, "check", None, execution.NativeOptions("fixture-base", gpu_only=True)
    )
    launched_check = len(launched)
    launched.clear()
    test_result = execution.native(
        registry, rows, "test", None, execution.NativeOptions(gpu_only=True)
    )
    # Then: all unmarked commands run; check stays partial for global_checks, test is complete.
    assert global_calls == []
    assert launched_check == sum(len(commands) for commands in rows[0]["gates"].values())
    assert check_result["skipped_commands"] == []
    assert check_result["partial"] is True
    assert check_result["gates_not_run"] == ["global_checks"]
    assert len(launched) == len(rows[0]["gates"]["test"])
    assert test_result["partial"] is False
    assert test_result["gates_not_run"] == []


def test_should_run_duplication_for_whole_component_when_preceding_free_component_skips_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: JAX marks duplication CPU-only; leave the following Triton row unmarked.
    repository(tmp_path)
    registry_path = tmp_path / "spec/quality-gates.json"
    document = json.loads(registry_path.read_text())
    for row in document["components"]:
        if row["component_id"] == "python_triton":
            del row["development"]["command_routes"]
    registry_path.write_text(json.dumps(document))
    registry = Registry.load(tmp_path)
    launched = _stub_native_dependencies(monkeypatch)
    # When: the GPU-only check processes both components in that order.
    result = execution.native(
        registry,
        registry.select("python", "python_jax") + registry.select("python", "python_triton"),
        "check",
        None,
        execution.NativeOptions("fixture-base", gpu_only=True),
    )
    # Then: skipping JAX's command does not suppress Triton's one required invocation.
    duplications = [argv for argv, _inputs in launched if "kamerton_quality.duplication" in argv]
    assert len(duplications) == 1
    skipped_duplications = [
        row
        for row in result["skipped_commands"]
        if row["gate"] == "duplication" and row["disposition"] == SKIPPED_GPU_ONLY
    ]
    assert [row["component"] for row in skipped_duplications] == ["python_jax"]


@pytest.mark.parametrize(
    "disposition",
    [
        pytest.param(SKIPPED_NO_GPU, id="skipped-no-gpu"),
        pytest.param(SKIPPED_GPU_ONLY, id="skipped-gpu-only"),
    ],
)
def test_should_block_consumer_when_same_output_build_producer_was_skipped(
    disposition: str,
) -> None:
    # Given: a build row that reports a skip and a consumer test on the same build directory.
    build_cmd = ("cmake", "--build", "build/cpp-hip/example")
    test_cmd = ("ctest", "--test-dir", "build/cpp-hip/example")
    component = QualityComponent(
        "cpp_hip",
        "compiled",
        Path("src/cpp/hip"),
        {"build": (build_cmd,), "test": (test_cmd,)},
        SourceBudgets(450, 80, 300, 10),
    )
    dispatched: list[str] = []
    observed: dict[str, dict[str, object]] = {}

    def execute(row: gate_execution.GateRow) -> dict[str, object]:
        dispatched.append(row.gate)
        if row.gate == "build":
            return {"observed_exit": None, "disposition": disposition}
        return {"observed_exit": 0}

    # When: run_families runs the pair without skipping the consumer.
    passed = gate_execution.run_families(
        [component],
        execute,
        observe=lambda row, result: observed.__setitem__(row.gate, dict(result)),
    )
    # Then: the skipped build never satisfies the consumer; the consumer is refused, not dispatched.
    assert passed is False
    assert dispatched == ["build"]
    assert observed["test"]["status"] == "unavailable"
    assert observed["test"]["blocked_by"] == ["cpp_hip:build:0"]


@dataclass(frozen=True, slots=True)
class _PairedBuildCase:
    mode: str
    build_scope: str
    test_scope: str
    expected_passed: bool


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_PairedBuildCase("gpu_only", FREE, FREE, True), id="both-skipped-gpu-only"),
        pytest.param(
            _PairedBuildCase("no_gpu", DECLARED, DECLARED, True), id="both-skipped-no-gpu"
        ),
        pytest.param(
            _PairedBuildCase("gpu_only", FREE, DECLARED, False),
            id="skipped-build-blocks-live-test-gpu-only",
        ),
        pytest.param(
            _PairedBuildCase("no_gpu", DECLARED, FREE, False),
            id="skipped-build-blocks-live-test-no-gpu",
        ),
    ],
)
def test_should_skip_paired_rows_cleanly_while_blocking_unbuilt_consumers_when_gpu_mode_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _PairedBuildCase,
) -> None:
    # Given: a build and a consumer test sharing one build directory under --gpu-only or --no-gpu.
    registry = repository(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    build_cmd = ("cmake", "--build", "build/cpp-hip/example")
    test_cmd = ("ctest", "--test-dir", "build/cpp-hip/example")
    component = QualityComponent(
        "cpp_hip",
        "compiled",
        Path("src/cpp/hip"),
        {"build": (build_cmd,), "test": (test_cmd,)},
        SourceBudgets(450, 80, 300, 10),
    )
    scopes: dict[tuple[str, str], dict[tuple[str, ...], str]] = {
        ("cpp_hip", "build"): {build_cmd: case.build_scope},
        ("cpp_hip", "test"): {test_cmd: case.test_scope},
    }
    launched: list[tuple[str, ...]] = []

    def capture(
        _root: Path, command: list[str], _inputs: object, _stem: Path, _lease: object = None
    ) -> int:
        launched.append(tuple(command))
        return 0

    monkeypatch.setattr(native_rows, "run_logged", capture)
    options = execution.NativeOptions(
        no_gpu=case.mode == "no_gpu",
        gpu_only=case.mode == "gpu_only",
        scopes=scopes,
    )
    # When: native_rows runs the pair through the real executor.
    passed, commands = native_rows.run_rows(registry, [component], options, {}, logs)
    # Then: intentionally skipped pairs report skips cleanly; an unbuilt live consumer fails closed.
    assert passed is case.expected_passed
    assert launched == []
    if case.expected_passed:
        expected_disposition = SKIPPED_GPU_ONLY if case.mode == "gpu_only" else SKIPPED_NO_GPU
        assert [row["disposition"] for row in commands] == [
            expected_disposition,
            expected_disposition,
        ]
    else:
        assert [row["gate"] for row in commands] == ["build"]


def test_should_run_gpu_test_when_disjoint_host_build_is_skipped_in_gpu_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: disjoint host and device build directories, with host rows skipped in --gpu-only.
    registry = repository(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    host_build = ("cmake", "--build", "build/cpp-hip/host-release")
    device_build = ("cmake", "--build", "build/cpp-hip/device-release")
    host_test = ("ctest", "--test-dir", "build/cpp-hip/host-release")
    device_test = ("ctest", "--test-dir", "build/cpp-hip/device-release")
    component = QualityComponent(
        "cpp_hip",
        "compiled",
        Path("src/cpp/hip"),
        {"build": (device_build, host_build), "test": (host_test, device_test)},
        SourceBudgets(450, 80, 300, 10),
    )
    scopes: dict[tuple[str, str], dict[tuple[str, ...], str]] = {
        ("cpp_hip", "build"): {device_build: DECLARED, host_build: FREE},
        ("cpp_hip", "test"): {host_test: FREE, device_test: DECLARED},
    }
    launched: list[tuple[str, ...]] = []

    def capture(
        _root: Path, command: list[str], _inputs: object, _stem: Path, _lease: object = None
    ) -> int:
        launched.append(tuple(command))
        return 0

    monkeypatch.setattr(native_rows, "run_logged", capture)
    # When: --gpu-only runs the split compiled component.
    passed, commands = native_rows.run_rows(
        registry, [component], execution.NativeOptions(gpu_only=True, scopes=scopes), {}, logs
    )
    # Then: device build & device test run; host build & host test both report skipped_gpu_only.
    assert passed is True
    assert launched == [device_build, device_test]
    skipped = [row for row in commands if row.get("disposition") == SKIPPED_GPU_ONLY]
    assert [(row["gate"], tuple(row["argv"])) for row in skipped] == [
        ("build", host_build),
        ("test", host_test),
    ]


def test_should_keep_runner_builds_when_harness_tests_run_in_gpu_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: proven GPU-free .NET components and an unmarked changed smoke_harness component.
    registry = _registry_with_proven_dotnet(tmp_path, unmark_smoke_harness=True)
    launched = _stub_native_dependencies(monkeypatch, changed={"smoke_harness"})
    _stub_dotnet_inputs(monkeypatch)
    # When: check --gpu-only runs while smoke_harness:test stays unmarked (WHOLE).
    execution.native(
        registry,
        registry.select(None, "python_jax"),
        "check",
        None,
        execution.NativeOptions("fixture-base", gpu_only=True),
    )
    # Then: .NET runner builds still run because smoke_harness:test runs.
    assert any(argv[:2] == ["dotnet", "build"] for argv, _inputs in launched)


def test_should_omit_synthetic_runner_builds_when_harness_tests_skip_in_gpu_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: proven GPU-free .NET components and smoke_harness:test explicitly marked FREE.
    registry = _registry_with_proven_dotnet(tmp_path)
    launched = _stub_native_dependencies(monkeypatch, changed={"smoke_harness"})
    _stub_dotnet_inputs(monkeypatch)
    smoke_row = next(row for row in registry.components if row["component_id"] == "smoke_harness")
    scopes: dict[tuple[str, str], dict[tuple[str, ...], str]] = dict(
        gpu_routing.plan_scopes(registry.select(None, "python_jax"), "check", None)
    )
    scopes[("smoke_harness", "test")] = {
        tuple(str(part) for part in cmd): FREE for cmd in smoke_row["gates"]["test"]
    }
    # When: check --gpu-only runs while smoke_harness:test is skipped as FREE.
    execution.native(
        registry,
        registry.select(None, "python_jax"),
        "check",
        None,
        execution.NativeOptions("fixture-base", gpu_only=True, scopes=scopes),
    )
    # Then: synthetic .NET runner builds are omitted when smoke_harness:test does not run.
    assert not any(argv[:2] == ["dotnet", "build"] for argv, _inputs in launched)


def test_should_report_partial_notice_when_a_gpu_only_command_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a --gpu-only check on python_jax whose GPU test exits non-zero.
    registry = repository(tmp_path)
    _stub_native_dependencies(monkeypatch)
    monkeypatch.setattr(native_rows, "run_logged", lambda *_args, **_kwargs: 1)
    # When: check --gpu-only runs and fails.
    with pytest.raises(BuildError, match="Native gate failed") as caught:
        execution.native(
            registry,
            registry.select(None, "python_jax"),
            "check",
            None,
            execution.NativeOptions("fixture-base", gpu_only=True),
        )
    # Then: failure exits 1 and stderr still reports the partial GPU-only summary.
    assert caught.value.code == 1
    stderr = capsys.readouterr().err
    assert "PARTIAL RUN (--gpu-only): 1 command(s) ran, 5 GPU-free command(s) skipped" in stderr
    assert "global_checks" in stderr


def test_should_skip_marked_smoke_harness_when_registry_marks_it_gpu_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a registry where smoke_harness carries top-level proven_gpu_free=True and changed.
    repository(tmp_path)
    registry_path = tmp_path / "spec/quality-gates.json"
    document = json.loads(registry_path.read_text())
    for row in document["components"]:
        if row["component_id"] in {"dotnet_educational", "dotnet_optimized"}:
            row["development"]["proven_gpu_free"] = True
        elif row["component_id"] == "smoke_harness":
            row["proven_gpu_free"] = True
    registry_path.write_text(json.dumps(document))
    registry = Registry.load(tmp_path)
    launched = _stub_native_dependencies(monkeypatch, changed={"smoke_harness"})
    _stub_dotnet_inputs(monkeypatch)
    # When: check --gpu-only plans scopes directly from the registry without manual overrides.
    execution.native(
        registry,
        registry.select(None, "python_jax"),
        "check",
        None,
        execution.NativeOptions("fixture-base", gpu_only=True),
    )
    # Then: smoke_harness and synthetic .NET runner builds are both skipped automatically.
    assert not any("kamerton_smoke" in arg for argv, _inputs in launched for arg in argv)
    assert not any(argv[:2] == ["dotnet", "build"] for argv, _inputs in launched)
