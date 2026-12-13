"""Gate-registry C++ configure reuse and CPU-only host CTest --parallel guards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from kamerton_build import configure_reuse
from kamerton_quality import ctest_scripts, gate_registry
from kamerton_quality.gate_registry import QualityComponent, RegistryError, SourceBudgets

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
