"""Bounded registered-family concurrency, shared resources and deterministic results."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from threading import Barrier, Event, Lock

import pytest
from kamerton_quality import gate_execution, gate_registry, resource_classification
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets


def _component(
    identifier: str, path: str, **gates: tuple[tuple[str, ...], ...]
) -> QualityComponent:
    return QualityComponent(
        identifier, "compiled", Path(path), gates, SourceBudgets(450, 80, 300, 10)
    )


def test_should_overlap_independent_families_when_two_workers_are_available(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: Two disjoint roots and a barrier that requires both child launches to overlap.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    barrier = Barrier(2, timeout=3)
    components = (
        _component("canonical_reference", "canonical-reference", format=(("first",),)),
        _component("quality_tools", "tools/quality", format=(("second",),)),
    )

    def execute(_row: gate_execution.GateRow) -> Mapping[str, object]:
        barrier.wait()
        return {"observed_exit": 0}

    # When: Existing registered rows execute through the family scheduler.
    assert gate_execution.run_families(components, execute)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    # Then: Actual overlap occurs but structured results retain original registry order.
    assert [row["component_id"] for row in rows] == [row.component_id for row in components]
    assert [row["argv"] for row in rows] == [["first"], ["second"]]


def test_should_capture_actual_row_duration_when_a_registered_command_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: One existing registered row and an observed two-point monotonic clock.
    component = _component("quality_tools", "tools/quality", test=(("test",),))
    observed: list[Mapping[str, object]] = []
    clock = iter((10.0, 12.5))
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    # When: The ordinary executor captures the result for its language producer.
    passed = gate_execution.run_families(
        (component,),
        lambda _row: {"observed_exit": 0},
        observe=lambda _row, result: observed.append(result),
    )
    # Then: Timing is the actual row interval, not a second benchmark or inferred suite cost.
    assert passed
    assert observed == [{"observed_exit": 0, "elapsed_seconds": 2.5}]


def test_should_share_one_duplication_result_when_families_run_in_parallel(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: Three registered consumers of one exact duplication argv.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 3)
    components = tuple(
        _component(identifier, identifier, duplication=(("duplicate-scan",),))
        for identifier in ("canonical_reference", "quality_tools", "smoke_harness")
    )
    launched: list[str] = []

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        launched.append(row.component.component_id)
        return {"observed_exit": 7}

    # When: The shared gate fails once and its result is projected to every consumer.
    assert not gate_execution.run_families(components, execute)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    # Then: No retry hides the failure and existing shared-result origin fields are retained.
    assert launched == ["canonical_reference"]
    assert [row["observed_exit"] for row in rows] == [7, 7, 7]
    assert "disposition" not in rows[0]
    assert all(row["disposition"] == "shared_current_run_result" for row in rows[1:])
    assert all(row["source_component_id"] == "canonical_reference" for row in rows[1:])
    assert all(row["source_command_index"] == 0 for row in rows[1:])


def test_should_continue_independent_rows_when_build_and_launch_fail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: A failed compiled producer, an unrelated launch failure, and a runnable family.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 3)
    components = (
        _component("cpp_hip", "src/cpp/hip", build=(("build",),), test=(("ctest",),)),
        _component("quality_tools", "tools/quality", format=(("missing",),)),
        _component("smoke_harness", "tools/test-harness", format=(("pass",),)),
    )
    launched: list[str] = []

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        launched.append(row.argv[0])
        if row.argv == ("missing",):
            raise FileNotFoundError("planted absent executable")
        return {"observed_exit": int(row.argv == ("build",))}

    # When: All independent families are considered despite both failure forms.
    with pytest.raises(FileNotFoundError, match="planted absent executable"):
        gate_execution.run_families(components, execute)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    # Then: Dependent ctest is honestly unavailable and neither failure drops the passing row.
    assert sorted(launched) == ["build", "missing", "pass"]
    assert rows[1]["status"] == "unavailable" and "observed_exit" not in rows[1]
    assert rows[1]["blocked_by"] == ["cpp_hip:build:0"]
    assert rows[2]["observed_exit"] is None and rows[2]["error_type"] == "FileNotFoundError"
    assert rows[3]["observed_exit"] == 0


@pytest.mark.parametrize(
    ("first", "second", "path"),
    (
        pytest.param("rust_burn", "rust_cubecl", "src/rust", id="shared-rust-target"),
        pytest.param(
            "dotnet_educational", "dotnet_optimized", "src/dotnet", id="shared-dotnet-output"
        ),
    ),
)
def test_should_serialize_shared_family_outputs_when_components_share_a_root(
    monkeypatch: pytest.MonkeyPatch, first: str, second: str, path: str
) -> None:
    # Given: Two components sharing real output roots and an independent CPU lane.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 3)
    cpu_started = Event()
    launched: list[str] = []
    components = (
        _component(first, path, build=(("first",),)),
        _component(second, path, build=(("second",),)),
        _component("quality_tools", "tools/quality", format=(("cpu",),)),
    )

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        if row.argv == ("cpu",):
            cpu_started.set()
        if row.argv == ("first",):
            assert cpu_started.wait(3)
        launched.append(row.argv[0])
        return {"observed_exit": 0}

    # When: The independent CPU family overlaps the shared-root lane.
    assert gate_execution.run_families(components, execute)
    # Then: Both components retain their required runs and serialize the shared target/output.
    assert launched.index("first") < launched.index("second")
    assert launched.index("cpu") < launched.index("first")


@pytest.mark.parametrize(
    ("second", "path", "argv"),
    (
        pytest.param(
            "rust_cubecl",
            "src/rust",
            ("cargo", "test", "--features", "hip"),
            id="rust-cubecl-device",
        ),
        pytest.param("python_iree", "src/python/iree", ("device-test",), id="iree-native-device"),
        pytest.param(
            "julia",
            "src/julia",
            ("env", "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND=rocm", "julia", "device.jl"),
            id="julia-reactant-device",
        ),
    ),
)
def test_should_exclude_other_gpu_children_when_one_device_test_is_active(
    monkeypatch: pytest.MonkeyPatch,
    second: str,
    path: str,
    argv: tuple[str, ...],
) -> None:
    # Given: Two GPU consumers in disjoint roots plus a CPU child that releases the first.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 3)
    cpu_started = Event()
    first_started = Event()
    second_started = Event()
    guard = Lock()
    active = 0
    peak = 0
    components = (
        _component("cpp_hip", "src/cpp/hip", test=(("ctest", "gate-device"),)),
        _component(second, path, test=(argv,)),
        _component("quality_tools", "tools/quality", format=(("cpu",),)),
    )

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        nonlocal active, peak
        if row.argv == ("cpu",):
            assert first_started.wait(3)
            try:
                assert not second_started.wait(0.05)
            finally:
                cpu_started.set()
            return {"observed_exit": 0}
        with guard:
            active += 1
            peak = max(peak, active)
            if active == 1:
                first_started.set()
            else:
                second_started.set()
        assert cpu_started.wait(3)
        with guard:
            active -= 1
        return {"observed_exit": 0}

    # When: Device tests execute alongside CPU work.
    assert gate_execution.run_families(components, execute)
    # Then: GPU children never overlap, without excluding the independent CPU lane.
    assert peak == 1 and active == 0 and cpu_started.is_set()


@pytest.mark.parametrize(
    ("component", "gate", "device"),
    (
        pytest.param("python_iree", "test", True, id="iree-device-test"),
        pytest.param("python_iree", "lint", False, id="iree-cpu-lint"),
        pytest.param("python_jax", "test", False, id="jax-cpu-test"),
    ),
)
def test_should_classify_only_actual_device_consumers_when_python_gates_are_selected(
    component: str,
    gate: str,
    device: bool,
) -> None:
    # Given: IREE native tests and unchanged CPU-only lint/JAX gates.
    # When: the existing resource dispatcher classifies the registered gate.
    resources = resource_classification.gate_resources(component, gate, ("python", "-m", "pytest"))
    # Then: only the actual native test must hold the shared GPU token.
    assert ("gpu" in resources) is device


@pytest.mark.parametrize(
    "component",
    (pytest.param("python_jax", id="jax"), pytest.param("python_triton", id="triton")),
)
def test_should_classify_only_rocm_row_when_registered_python_test_gates_are_selected(
    component: str,
) -> None:
    # Given: the actual registered test commands, the ROCm-marked device row last.
    root = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(root / "spec/quality-gates.json", root)
    *host, rocm = next(row for row in components if row.component_id == component).gates["test"]
    # When: the existing resource dispatcher classifies each registered test row.
    # Then: every other command stays CPU-only and the device row holds the device token.
    assert all(
        "gpu" not in resource_classification.gate_resources(component, "test", row) for row in host
    )
    assert "gpu" in resource_classification.gate_resources(component, "test", rocm)


def test_should_reserve_a_device_when_a_julia_command_can_use_it() -> None:
    # Given: the real per-command route marks, including the host-only bridge build.
    root = Path(__file__).resolve().parents[4]
    document = json.loads((root / "spec/quality-gates.json").read_bytes())
    (component,) = (row for row in document["components"] if row["component_id"] == "julia")
    routes = component["development"]["command_routes"]
    assert {"cpu", "gpu"} <= set(routes["test"])
    assert {"both", "both_gpu_free"} <= set(routes["build"])
    # When: classify each registered command by its required resources.
    # Then: every job that can touch the GPU holds the token; host jobs do not.
    for gate, commands in component["gates"].items():
        for argv, route in zip(commands, routes[gate], strict=True):
            resources = resource_classification.gate_resources("julia", gate, argv)
            assert ("gpu" in resources) == (route in {"gpu", "both"}), (gate, argv)


def test_should_hold_device_token_when_registered_mojo_test_gate_runs_gpu_targets() -> None:
    # Given: the actual registered Mojo CPU/GPU test rows and lint command.
    root = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(root / "spec/quality-gates.json", root)
    mojo = next(row for row in components if row.component_id == "mojo")
    (cpu_test, gpu_test), (lint,) = mojo.gates["test"], mojo.gates["lint"]
    # When: the existing resource dispatcher classifies all three rows.
    # Then: only the GPU test row holds the GPU; CPU test and lint leave it free.
    assert "gpu" not in resource_classification.gate_resources("mojo", "test", cpu_test)
    assert "gpu" in resource_classification.gate_resources("mojo", "test", gpu_test)
    assert "gpu" not in resource_classification.gate_resources("mojo", "lint", lint)


def test_should_leave_device_token_free_when_other_mojo_rows_name_their_target() -> None:
    # Given: the actual registered Mojo build, typecheck, format, lint and duplication commands.
    root = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(root / "spec/quality-gates.json", root)
    mojo = next(row for row in components if row.component_id == "mojo")
    gates = ("build", "typecheck", "format", "lint", "duplication")
    rows = [(gate, argv) for gate in gates for argv in mojo.gates[gate]]
    # When: the existing resource dispatcher classifies each row.
    holding = [
        gate
        for gate, argv in rows
        if "gpu" in resource_classification.gate_resources("mojo", gate, argv)
    ]
    # Then: none holds the GPU. Every Mojo compile names its accelerator, so none opens the
    # device (src/mojo/tests/compile_target); only the test row's GPU targets need the token.
    assert [gate for gate, _ in rows] == list(gates)
    assert holding == []


def test_should_hold_rust_target_when_mojo_gates_build_the_formatter_shim() -> None:
    # Given: the actual registered Mojo build, CPU/GPU test, and lint commands.
    root = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(root / "spec/quality-gates.json", root)
    mojo = next(row for row in components if row.component_id == "mojo")
    (build,), (cpu_test, gpu_test), (lint,) = (
        mojo.gates["build"],
        mojo.gates["test"],
        mojo.gates["lint"],
    )
    # When: the existing resource dispatcher classifies the rows.
    # Then: build and both test rows hold the shared Rust build folder; lint does not.
    assert "rust-target" in resource_classification.gate_resources("mojo", "build", build)
    assert "rust-target" in resource_classification.gate_resources("mojo", "test", cpu_test)
    assert "rust-target" in resource_classification.gate_resources("mojo", "test", gpu_test)
    assert "rust-target" not in resource_classification.gate_resources("mojo", "lint", lint)


def test_should_preserve_disjoint_build_consumers_when_only_one_configuration_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: HIP host and device have distinct actual CMake producer/consumer directories.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    component = _component(
        "cpp_hip",
        "src/cpp/hip",
        build=(
            ("cmake", "-B", "gate-host"),
            ("cmake", "--build", "gate-host"),
            ("cmake", "-B", "gate-device"),
            ("cmake", "--build", "gate-device"),
        ),
        test=(("ctest", "--test-dir", "gate-host"), ("ctest", "--test-dir", "gate-device")),
    )
    launched: list[tuple[str, ...]] = []

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        launched.append(row.argv)
        return {"observed_exit": int(row.argv == ("cmake", "-B", "gate-host"))}

    # When: Host configuration fails while the device producer succeeds.
    assert not gate_execution.run_families((component,), execute)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    # Then: Only actual host consumers are unavailable; the independent device test runs.
    assert [row["status"] for row in rows if "status" in row] == ["unavailable", "unavailable"]
    assert ("cmake", "--build", "gate-host") not in launched
    assert ("ctest", "--test-dir", "gate-host") not in launched
    assert ("ctest", "--test-dir", "gate-device") in launched


@pytest.mark.parametrize("workers", [1, 3], ids=["one-worker", "three-workers"])
def test_should_start_harness_tests_after_dotnet_builds_when_both_are_selected(
    monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    # Given: Two .NET build rows, one slow, and the harness test row that starts the runners.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: workers)
    components = (
        _component("smoke_harness", "tools/test-harness", test=(("harness-test",),)),
        _component("dotnet_educational", "src/dotnet-educational", build=(("build-educational",),)),
        _component("dotnet_optimized", "src/dotnet-optimized", build=(("build-optimized",),)),
    )
    built: list[str] = []
    seen_at_test: list[list[str]] = []

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        if row.gate == "test":
            seen_at_test.append(list(built))
        else:
            time.sleep(0.2 if row.component.component_id == "dotnet_optimized" else 0)
            built.append(row.component.component_id)
        return {"observed_exit": 0}

    # When: The registered rows execute through the family scheduler.
    assert gate_execution.run_families(components, execute)
    # Then: The harness test saw both builds finished, however many workers there are.
    assert seen_at_test == [["dotnet_educational", "dotnet_optimized"]]


def test_should_not_wait_for_builds_when_no_dotnet_component_is_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Only the harness test row.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 1)
    component = _component("smoke_harness", "tools/test-harness", test=(("harness-test",),))
    launched: list[str] = []

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        launched.append(row.gate)
        return {"observed_exit": 0}

    # When: It executes through the family scheduler.
    passed = gate_execution.run_families((component,), execute)
    # Then: It runs at once; no build is awaited.
    assert passed
    assert launched == ["test"]


def test_should_overlap_non_coverage_ordinary_suites_when_workers_are_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: three disjoint ordinary families that do not read or write build/coverage.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 3)
    barrier = Barrier(3, timeout=3)
    components = (
        _component("canonical_reference", "canonical-reference", test=(("pytest", "canon"),)),
        _component("quality_tools", "tools/quality", test=(("pytest", "quality"),)),
        _component("dotnet_educational", "src/dotnet", build=(("dotnet", "build"),)),
    )

    def execute(_row: gate_execution.GateRow) -> Mapping[str, object]:
        barrier.wait()
        return {"observed_exit": 0}

    # When: the ordinary family scheduler dispatches them concurrently.
    passed = gate_execution.run_families(components, execute)
    # Then: all three genuinely overlap and no non-coverage registered test row holds the lock.
    assert passed
    root = Path(__file__).resolve().parents[4]
    registered = gate_registry.load_quality_components(root / "spec/quality-gates.json", root)
    for component in registered:
        for argv in component.gates.get("test", ()):
            if any("build/coverage" in part for part in argv):
                continue
            assert "coverage-evidence" not in resource_classification.gate_resources(
                component.component_id, "test", argv
            )


def test_should_retain_coverage_evidence_and_output_locks_when_commands_touch_shared_outputs() -> (
    None
):
    # Given: registered commands touching build/coverage, .NET outputs, and Rust targets.
    root = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(root / "spec/quality-gates.json", root)
    triton = next(row for row in components if row.component_id == "python_triton")
    # When: gate_resources classifies genuine coverage writers alongside .NET and Rust gates.
    cleanup_resources = resource_classification.gate_resources(
        "python_triton", "test", triton.gates["test"][0]
    )
    triton_host_resources = resource_classification.gate_resources(
        "python_triton", "test", triton.gates["test"][1]
    )
    dotnet_resources = resource_classification.gate_resources(
        "dotnet_educational", "build", ("dotnet", "build")
    )
    rust_resources = resource_classification.gate_resources(
        "rust_educational", "test", ("cargo", "test")
    )
    # Then: build/coverage writers hold coverage-evidence; .NET/Rust output locks remain intact.
    assert "coverage-evidence" in cleanup_resources
    assert "coverage-evidence" in triton_host_resources
    assert "dotnet-output" in dotnet_resources and "coverage-evidence" not in dotnet_resources
    assert "rust-target" in rust_resources and "coverage-evidence" not in rust_resources


def test_should_omit_gpu_lock_when_rust_burn_or_cubecl_runs_cpu_lib_tests() -> None:
    # Given: Live rust_burn and rust_cubecl train CPU --lib rows vs ROCm/HIP rows.
    root = Path(__file__).resolve().parents[4]
    by_id = {
        row.component_id: row
        for row in gate_registry.load_quality_components(root / "spec/quality-gates.json", root)
    }
    # When: gate_resources classifies the CPU-only debug --lib row vs the device rows.
    burn_cpu = resource_classification.gate_resources(
        "rust_burn", "test", by_id["rust_burn"].gates["test"][0]
    )
    burn_gpu = resource_classification.gate_resources(
        "rust_burn", "test", by_id["rust_burn"].pre_push_gates["test"][0]
    )
    cubecl_cpu = resource_classification.gate_resources(
        "rust_cubecl", "test", by_id["rust_cubecl"].gates["test"][0]
    )
    cubecl_gpu = resource_classification.gate_resources(
        "rust_cubecl", "test", by_id["rust_cubecl"].pre_push_gates["test"][0]
    )
    # Then: CPU --lib rows hold only rust-target; ROCm/HIP rows also hold gpu.
    assert burn_cpu == frozenset({"rust-target"})
    assert cubecl_cpu == frozenset({"rust-target"})
    assert {"rust-target", "gpu"} <= burn_gpu
    assert {"rust-target", "gpu"} <= cubecl_gpu


def test_should_not_serialize_commands_when_arguments_point_under_coverage_tmp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Two families whose arguments carry scratch files under build/coverage/tmp.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    scratch_arg = "/work/build/coverage/tmp/pytest-of-root/case/first.ready"
    scratch_shell = ("/usr/bin/bash", "-c", f"touch '{scratch_arg}'")
    shared_abs = ("python", "/work/build/coverage/python/coverage.json")
    assert "coverage-evidence" not in resource_classification.gate_resources(
        "canonical_reference", "format", ("python", scratch_arg)
    )
    assert "coverage-evidence" not in resource_classification.gate_resources(
        "quality_tools", "format", scratch_shell
    )
    assert "coverage-evidence" in resource_classification.gate_resources(
        "quality_tools", "test", shared_abs
    )
    barrier = Barrier(2, timeout=3)
    components = (
        _component("canonical_reference", "canonical-reference", format=(("python", scratch_arg),)),
        _component("quality_tools", "tools/quality", format=(scratch_shell,)),
    )
    # When: The scheduler runs both families concurrently.
    passed = gate_execution.run_families(
        components, lambda _row: (barrier.wait(), {"observed_exit": 0})[1]
    )
    # Then: Scratch paths under build/coverage/tmp do not serialize disjoint families.
    assert passed
