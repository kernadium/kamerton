"""Execute the real Kokkos CMake registration selection against host fixtures."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

SOURCE_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("none", id="actual-preview-rows"),
        pytest.param("absent-engine", id="unregistered-engine"),
        pytest.param("absent-layout", id="missing-layout"),
        pytest.param("provider", id="foreign-provider"),
        pytest.param("configuration", id="foreign-bf16-configuration"),
        pytest.param("executable", id="foreign-executable"),
    ],
)
def test_should_derive_registration_when_actual_engine_and_layout_rows_match(
    tmp_path: Path, mutation: str
) -> None:
    # Given: exact installed rows and one adjacent identity change, not a runtime claim.
    engines = json.loads((SOURCE_ROOT / "spec/engines.json").read_bytes())
    layout = json.loads((SOURCE_ROOT / "spec/cpp-package-layout.json").read_bytes())
    row = next(row for row in layout["engines"] if row["engine_id"] == "cpp_kokkos")
    route = row["routes"][0]
    proposal = json.loads(
        (SOURCE_ROOT / "src/cpp/kokkos/resources/registration-proposal.json").read_bytes()
    )["requested_execution"]
    settings = [f'set(kamerton_repository "{tmp_path}")']
    settings.extend(
        f'set(proposal_{field} "{proposal[field]}")'
        for field in ("backend_id", "provider_id", "target_id", "device_id", "configuration_id")
    )
    settings.append(f'set(proposal_bf16_configuration_id "{route["configuration_ids"][1]}")')
    if mutation == "absent-engine":
        engines["engines"] = [row for row in engines["engines"] if row["engine_id"] != "cpp_kokkos"]
    elif mutation == "absent-layout":
        layout["engines"].remove(row)
    elif mutation == "provider":
        route["provider_id"] = "hipblaslt"
    elif mutation == "configuration":
        route["configuration_ids"][1] = "foreign_bf16_configuration"
    elif mutation == "executable":
        row["executable"]["name"] = "kamerton-engine-cpp_hip"
    registry = tmp_path / "spec"
    registry.mkdir()
    (registry / "engines.json").write_text(json.dumps(engines), encoding="utf-8")
    (registry / "cpp-package-layout.json").write_text(json.dumps(layout), encoding="utf-8")
    cmake = (SOURCE_ROOT / "src/cpp/kokkos/CMakeLists.txt").read_text(encoding="utf-8")
    # Extract the complete registration selector, not later fixture/format configuration.
    registration = cmake.split("set(kamerton_kokkos_registered false)", 1)[1].split(
        "set(kamerton_strict_fixture_source_path", 1
    )[0]
    assert "set(kamerton_kokkos_registered true)" in registration
    script = tmp_path / "registration.cmake"
    script.write_text(
        "\n".join(settings)
        + "\nset(kamerton_kokkos_registered false)\n"
        + registration
        + '\nmessage("registered=${kamerton_kokkos_registered}")\n',
        encoding="utf-8",
    )
    # When: CMake executes the actual shipped selector, without compiling or touching a GPU.
    result = subprocess.run(
        [str(fixture_executable("cmake")), "-P", str(script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    # Then: only the exact present preview registration gets the true producer flag.
    assert result.returncode == 0, result.stderr
    assert result.stderr.strip() == f"registered={'true' if mutation == 'none' else 'false'}"


def test_should_separate_release_build_when_debug_lint_is_registered() -> None:
    # Given: the actual quality registry, not a test-only command profile.
    registry = json.loads((SOURCE_ROOT / "spec/quality-gates.json").read_bytes())
    component = next(row for row in registry["components"] if row["component_id"] == "cpp_kokkos")
    # When: shipping and quality-tool commands are selected independently.
    gates = component["gates"]
    # Then: optimized shipping execution cannot inherit inline Debug clang-tidy.
    assert "-DCMAKE_BUILD_TYPE=Release" in gates["build"][0]
    assert "-DKAMERTON_ENABLE_CLANG_TIDY=OFF" in gates["build"][0]
    assert "-DCMAKE_BUILD_TYPE=Debug" in gates["lint"][0]
    assert "-DKAMERTON_ENABLE_CLANG_TIDY=ON" in gates["lint"][0]
    assert gates["test"][0][2] == "build/cpp-kokkos/gate-device-release"
