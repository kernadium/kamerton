"""Gate-registry C++ configure reuse and CPU-only host CTest --parallel guards."""

from __future__ import annotations

import base64
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from kamerton_build import configure_reuse, gpu_authority
from kamerton_quality import ctest_scripts, gate_registry, integrated_gpu_authority
from kamerton_quality.gate_registry import QualityComponent, RegistryError, SourceBudgets

from tools.quality.tests.build_frontdoor.gpu_authority_support import shared_lock
from tools.quality.tests.build_frontdoor.test_cpp_configure_reuse import ARGV as FRESH_ARGV
from tools.quality.tests.build_frontdoor.test_cpp_configure_reuse import Tree


def test_should_reuse_cpp_configure_when_gate_registry_inputs_are_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A C++ build tree with a registered `cmake --fresh` build gate row.
    tree = Tree(tmp_path)
    component = QualityComponent(
        "cpp_hip",
        "compiled",
        Path("src/cpp/hip"),
        {"build": (tuple(FRESH_ARGV),)},
        SourceBudgets(450, 80, 300, 10),
    )
    launches: list[tuple[str, ...]] = []

    def fake_run_forwarded(command: Sequence[str], **_kwargs: object) -> int:
        launches.append(tuple(command))
        return 0

    monkeypatch.setattr(gate_registry, "run_forwarded", fake_run_forwarded)
    monkeypatch.setattr(
        gate_registry,
        "_ordinary_row_environment",
        lambda _root, _row, _env: dict(tree.env),
    )
    # When: First run configures fresh and records inputs; second run reuses; third run sees a
    # changed CMakeLists.txt and configures fresh again.
    logs1 = tmp_path / "logs1"
    logs1.mkdir()
    observed1: list[Mapping[str, object]] = []
    assert gate_registry.run_registered_gates(
        tree.root,
        (component,),
        recording=gate_registry.GateRecording(logs1, observe=lambda _r, obs: observed1.append(obs)),
    )
    assert len(launches) == 1
    assert (tree.build / configure_reuse.RECORD).is_file()

    logs2 = tmp_path / "logs2"
    logs2.mkdir()
    observed2: list[Mapping[str, object]] = []
    assert gate_registry.run_registered_gates(
        tree.root,
        (component,),
        recording=gate_registry.GateRecording(logs2, observe=lambda _r, obs: observed2.append(obs)),
    )
    assert len(launches) == 1
    assert observed2[0]["observed_exit"] == 0
    assert observed2[0]["configuration_reused"] is True

    (tree.root / "src/cpp/hip/CMakeLists.txt").write_text("project(y)\n", encoding="utf-8")
    logs3 = tmp_path / "logs3"
    logs3.mkdir()
    assert gate_registry.run_registered_gates(
        tree.root, (component,), recording=gate_registry.GateRecording(logs3)
    )
    # Then: Only the changed-input run invoked cmake --fresh again; verdicts stayed identical.
    expected_launches = 2
    assert len(launches) == expected_launches


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tree:
    """A C++ build tree, and a caller whose environment holds invented values only."""
    configured = Tree(tmp_path)
    configured.replace_session(monkeypatch)
    return configured


def _check(tree: Tree, name: str) -> Mapping[str, object]:
    """One integrated check that configures the tree in a real process; returns its observation."""
    logs = tree.root.parent / name
    logs.mkdir()
    component = QualityComponent(
        "cpp_hip",
        "compiled",
        Path("src/cpp/hip"),
        {"build": (tuple(FRESH_ARGV),)},
        SourceBudgets(450, 80, 300, 10),
    )
    observed: list[Mapping[str, object]] = []
    assert gate_registry.run_registered_gates(
        tree.root,
        (component,),
        recording=gate_registry.GateRecording(
            logs, observe=lambda _row, row_observed: observed.append(row_observed)
        ),
    )
    (configure,) = observed
    return configure


@pytest.mark.parametrize(
    ("gpu_slots", "caches"),
    [
        pytest.param(None, "build/cache/xdg", id="without the GPU authority"),
        pytest.param(2, "build/cache/xdg/slot-1", id="with a slot of the GPU authority"),
    ],
)
def test_should_give_cmake_the_closed_environment_and_record_exactly_it_when_a_check_configures(
    tree: Tree, monkeypatch: pytest.MonkeyPatch, gpu_slots: int | None, caches: str
) -> None:
    # Given: a CMake that writes down its environment, and a caller with a variable that the front
    # door does not pass on.
    tree.keep_launches()
    monkeypatch.setenv("SERVICE_PASSWORD", "invented one")
    plan = None
    if gpu_slots is not None:
        authority = gpu_authority.GpuAuthority(shared_lock(tree.outside), max_slots=gpu_slots)
        plan = gpu_authority.GpuPlan(authority, {})
    # When: a check runs, and another one after that variable changed.
    with integrated_gpu_authority.using_plan(plan):
        _check(tree, "first")
        monkeypatch.setenv("SERVICE_PASSWORD", "invented two")
        second = _check(tree, "second")
    # Then: CMake never got the variable. The record fits exactly what CMake got, with the slot's
    # cache folders that the check adds, and the second check needs no CMake.
    launched = tree.launched_environment()
    assert "SERVICE_PASSWORD" not in launched
    assert launched["XDG_CACHE_HOME"] == str(tree.root / caches)
    assert launched["AMD_COMGR_CACHE_DIR"] == str(tree.root / caches / "comgr")
    assert tree.refusal(env=launched) is None
    assert second["configuration_reused"] is True


def test_should_keep_the_tree_when_the_next_check_has_another_number_of_cpus(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a tree that a check configured on one CPU, where each command may use one thread.
    tree.keep_launches()
    monkeypatch.setattr(os, "sched_getaffinity", lambda _process: {0})
    _check(tree, "first")
    # When: a check runs on 64 CPUs, where each command may use more threads.
    monkeypatch.setattr(os, "sched_getaffinity", lambda _process: set(range(64)))
    second = _check(tree, "second")
    # Then: the tree is kept, because a configure gets no thread limit.
    assert second["configuration_reused"] is True
    assert "OMP_NUM_THREADS" not in tree.launched_environment()


def test_should_configure_again_when_a_variable_that_cmake_uses_changed_between_checks(
    tree: Tree, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a tree that a check configured with one Kokkos folder.
    tree.keep_launches()
    monkeypatch.setenv("Kokkos_ROOT", "/invented/one")
    _check(tree, "first")
    # When: a check runs with another folder.
    monkeypatch.setenv("Kokkos_ROOT", "/invented/two")
    second = _check(tree, "second")
    # Then: CMake ran again with the new value, and the message tells neither name nor value.
    assert "configuration_reused" not in second
    assert tree.launched_environment()["Kokkos_ROOT"] == "/invented/two"
    messages = capfd.readouterr().err
    assert "fresh configure: the environment changed\n" in messages
    assert "Kokkos_ROOT" not in messages
    assert "/invented/two" not in messages


def _forms(secret: str) -> list[bytes]:
    """A text as it is, and the part of its base64 form that stays the same whatever stands before
    or after it, for each of the three alignments."""
    encoded = [base64.b64encode(b" " * shift + secret.encode()) for shift in range(3)]
    return [secret.encode(), encoded[0][:-4], encoded[1][4:-4], encoded[2][4:-4]]


def test_should_write_a_secret_to_no_file_when_the_variables_that_hold_it_select_no_tool(
    tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a CMake that writes nothing, and a caller with a secret in a variable that CMake gets
    # and in one that it does not get. No tool of the build comes from either of them.
    secret = "invented-secret-of-the-caller"
    (tree.outside / "bin/cmake").write_text("#!/bin/sh\n")
    monkeypatch.setenv("Kokkos_ROOT", f"/opt/{secret}")
    monkeypatch.setenv("SERVICE_PASSWORD", secret)
    # When: an integrated check configures the tree and records its inputs.
    _check(tree, "first")
    # Then: no file holds the secret, neither as it is nor in base64.
    assert (tree.build / configure_reuse.RECORD).is_file()
    everything = tree.root.parent.rglob("*")
    written = {path: path.read_bytes() for path in everything if path.is_file()}
    assert not [
        path for path, content in written.items() for form in _forms(secret) if form in content
    ]


@pytest.mark.parametrize(
    ("command", "expected_dir"),
    [
        pytest.param(
            ["ctest", "--test-dir", "build/cpp-hip/gate-host-release", "--output-on-failure"],
            "build/cpp-hip/gate-host-release",
            id="hip-host-serial",
        ),
        pytest.param(
            [
                "ctest",
                "--test-dir",
                "build/cpp-hip/gate-host-release",
                "--output-on-failure",
                "--parallel",
                "4",
            ],
            "build/cpp-hip/gate-host-release",
            id="hip-host-parallel-4",
        ),
        pytest.param(
            [
                "ctest",
                "--test-dir",
                "build/hardware-limits/cpu-release",
                "--output-on-failure",
                "--parallel",
                "8",
            ],
            "build/hardware-limits/cpu-release",
            id="hardware-limits-cpu-parallel-8",
        ),
        pytest.param(
            ["ctest", "--test-dir", "build/cpp-hip/gate-device-release", "--output-on-failure"],
            "build/cpp-hip/gate-device-release",
            id="hip-device-serial",
        ),
    ],
)
def test_should_accept_ctest_commands_when_serial_or_cpu_host_parallel(
    command: list[str], expected_dir: str
) -> None:
    # Given: An admitted serial or CPU-only host parallel ctest command.
    # When: Validating and extracting its test directory.
    observed_dir = ctest_scripts.ctest_test_dir(command)
    # Then: The exact registered test directory is returned.
    assert observed_dir == expected_dir


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(
            [
                "ctest",
                "--test-dir",
                "build/cpp-hip/gate-device-release",
                "--output-on-failure",
                "--parallel",
                "4",
            ],
            id="hip-device-parallel-rejected",
        ),
        pytest.param(
            [
                "ctest",
                "--test-dir",
                "build/cpp-kokkos/gate-device-release",
                "--output-on-failure",
                "--parallel",
                "4",
            ],
            id="kokkos-device-parallel-rejected",
        ),
        pytest.param(
            [
                "ctest",
                "--test-dir",
                "build/hardware-limits/rocm-release",
                "--output-on-failure",
                "--parallel",
                "2",
            ],
            id="hardware-limits-rocm-parallel-rejected",
        ),
        pytest.param(
            [
                "ctest",
                "--test-dir",
                "build/cpp-hip/gate-host-release",
                "--output-on-failure",
                "--parallel",
                "0",
            ],
            id="zero-parallel-rejected",
        ),
        pytest.param(
            [
                "ctest",
                "--test-dir",
                "build/cpp-hip/gate-host-release",
                "--output-on-failure",
                "-R",
                "subset",
            ],
            id="filtered-subset-rejected",
        ),
    ],
)
def test_should_reject_ctest_commands_when_gpu_parallel_or_filtered(command: list[str]) -> None:
    # Given: A disallowed GPU-parallel, zero-parallel, or filtered ctest command.
    # When: Validating its ctest invocation contract.
    with pytest.raises(RegistryError) as exc_info:
        ctest_scripts.ctest_test_dir(command)
    # Then: Validation refuses with RegistryError.
    assert exc_info.value is not None
