"""Live toolchain manifest pins and install telemetry contract checks."""

from __future__ import annotations

import json
import re
import shutil
import tomllib
from pathlib import Path

import pytest
from kamerton_build import process_environment
from kamerton_quality.docs_site.facts.toolchain_facts import (
    toolchain_facts,
    toolchain_input_paths,
)

_ROOT = Path(__file__).resolve().parents[5]
_REACTANT_MANIFEST = Path("src/julia/Kamerton/environments/reactant/Manifest.toml")
_KOKKOS_CMAKE = Path("src/cpp/kokkos/CMakeLists.txt")
_INSTALL_DOC = _ROOT / "tools/docs-site/content/install.md"
_LIMITATIONS_DOC = _ROOT / "tools/docs-site/content/limitations.md"


def _independent_kokkos_kernels_pins(cmake_path: Path) -> tuple[str, str]:
    text = cmake_path.read_text(encoding="utf-8")
    hip_match = re.search(
        r"kamerton_find_kokkos_package\(\s*KokkosKernels\s+([\d.]+)\s+KokkosKernels_ROOT\s*\)",
        text,
    )
    openmp_match = re.search(
        r"kamerton_find_kokkos_package\(\s*KokkosKernels\s+([\d.]+)\s+"
        r"KAMERTON_KOKKOS_KERNELS_OPENMP_ROOT\s*\)",
        text,
    )
    assert hip_match is not None, "missing HIP KokkosKernels pin in CMakeLists.txt"
    assert openmp_match is not None, "missing OpenMP KokkosKernels pin in CMakeLists.txt"
    return hip_match.group(1), openmp_match.group(1)


def _independent_reactant_jll_version(manifest_path: Path) -> str:
    document = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    entries = document["deps"]["Reactant_jll"]
    assert isinstance(entries, list) and len(entries) == 1
    version = entries[0]["version"]
    assert isinstance(version, str) and version
    return version


def _stage_toolchain_inputs(target_root: Path) -> Path:
    for source_path in toolchain_input_paths(_ROOT):
        relative = source_path.relative_to(_ROOT)
        destination = target_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)
    return target_root / _REACTANT_MANIFEST


def test_should_derive_reactant_jll_pin_from_manifest_and_use_fact_in_install_when_loaded() -> None:
    # Given: independent Manifest.toml pin and live install.md source.
    expected_version = _independent_reactant_jll_version(_ROOT / _REACTANT_MANIFEST)
    install_source = _INSTALL_DOC.read_text(encoding="utf-8")
    # When: toolchain_facts and toolchain_input_paths read the repository.
    facts = toolchain_facts(_ROOT)
    inputs = toolchain_input_paths(_ROOT)
    # Then: reactant_jll matches Manifest.toml, Manifest.toml is an input, and install uses fact.
    assert facts["reactant_jll"] == expected_version
    assert (_ROOT / _REACTANT_MANIFEST) in inputs
    assert "{{fact:tool.reactant_jll}}" in install_source
    assert expected_version not in install_source


def test_should_derive_kokkos_kernels_pin_from_cmake_and_use_fact_in_docs_when_loaded() -> None:
    # Given: independent HIP and OpenMP KokkosKernels pins and live install/limitations sources.
    hip_version, openmp_version = _independent_kokkos_kernels_pins(_ROOT / _KOKKOS_CMAKE)
    install_source = _INSTALL_DOC.read_text(encoding="utf-8")
    limitations_source = _LIMITATIONS_DOC.read_text(encoding="utf-8")
    # When: toolchain_facts and toolchain_input_paths read the repository.
    facts = toolchain_facts(_ROOT)
    inputs = toolchain_input_paths(_ROOT)
    # Then: kokkos_kernels matches both CMake pins and both docs use the fact without literals.
    assert hip_version == openmp_version
    assert facts["kokkos_kernels"] == hip_version
    assert facts["kokkos_kernels"] == openmp_version
    assert (_ROOT / _KOKKOS_CMAKE) in inputs
    assert "{{fact:tool.kokkos_kernels}}" in install_source
    assert "{{fact:tool.kokkos_kernels}}" in limitations_source
    assert hip_version not in install_source
    assert hip_version not in limitations_source
    assert "/opt/kokkos-kernels-" not in install_source


@pytest.mark.parametrize(
    ("mutation", "expected_match"),
    [
        pytest.param("missing", "must pin exactly one Reactant_jll entry", id="missing-entry"),
        pytest.param("duplicate", "must pin exactly one Reactant_jll entry", id="duplicate-entry"),
        pytest.param("empty-version", "pins no Reactant_jll version", id="empty-version"),
        pytest.param("invalid-toml", "is not valid TOML", id="invalid-toml"),
    ],
)
def test_should_refuse_malformed_reactant_manifest_when_toolchain_facts_load(
    tmp_path: Path, mutation: str, expected_match: str
) -> None:
    # Given: a staged copy of toolchain inputs with a planted Reactant_jll manifest defect.
    manifest_path = _stage_toolchain_inputs(tmp_path)
    original = manifest_path.read_text(encoding="utf-8")
    if mutation == "missing":
        mutated = original.replace("[[deps.Reactant_jll]]", "[[deps.OtherPackage_jll]]")
    elif mutation == "duplicate":
        mutated = original + '\n[[deps.Reactant_jll]]\nversion = "0.0.999+0"\n'
    elif mutation == "empty-version":
        mutated = re.sub(
            r'(\[\[deps\.Reactant_jll\]\](?:\n(?!\[)[^\n]*)*\nversion\s*=\s*)"[^"]*"',
            r'\1"   "',
            original,
            count=1,
        )
        assert mutated != original
    else:
        mutated = "[[deps.Reactant_jll\nversion = unquoted\n"
    manifest_path.write_text(mutated, encoding="utf-8")
    # When: toolchain_facts loads the mutated repository inputs.
    # Then: it fails closed with an explicit diagnostic naming the defect.
    with pytest.raises(ValueError, match=expected_match):
        toolchain_facts(tmp_path)


def test_should_match_process_environment_telemetry_contract_when_install_doc_is_checked() -> None:
    # Given: live process_environment telemetry switches and install.md prose.
    dotnet_forced = process_environment.dotnet_environment(_ROOT)
    install_source = _INSTALL_DOC.read_text(encoding="utf-8")
    passthrough_switches = (
        "DOTNET_CLI_TELEMETRY_OPTOUT",
        "DOTNET_SDK_VULNERABILITY_CHECK_DISABLE",
        "ORT_DISABLE_TELEMETRY",
        "JULIA_PKG_SERVER",
    )
    # When: forced vs pass-through environments are evaluated with an empty caller shell.
    forced_env = process_environment.environment({}, root=_ROOT)
    # Then: .NET/ORT/Julia switches are caller pass-through only while workload notice & Modular
    # switches are forced unconditionally, matching install.md.
    for variable in passthrough_switches:
        assert variable in process_environment.CALLER_VARIABLES, variable
        assert variable not in forced_env, variable
        assert variable in install_source, variable
    assert "DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE" not in process_environment.CALLER_VARIABLES
    assert dotnet_forced["DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE"] == "true"
    assert forced_env["DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE"] == "true"
    assert forced_env["MODULAR_TELEMETRY_ENABLED"] == "false"
    assert forced_env["MAX_SERVE_DISABLE_TELEMETRY"] == "1"
    assert "only passes your shell's" in install_source
    assert "unconditionally forces both Modular" in install_source


def test_should_derive_mojo_cc_route_pins_from_quality_gates_when_loaded() -> None:
    # Given: live Mojo host cc pins from spec/quality-gates.json and the install.md mojo section.
    raw_mojo = json.loads((_ROOT / "spec/quality-gates.json").read_bytes())["frontdoor"][
        "families"
    ]["mojo"]
    expected_mixed = raw_mojo["tool_versions"]["cc"]
    expected_cpu = raw_mojo["route_tool_versions"]["cpu"]["cc"]
    install_source = _INSTALL_DOC.read_text(encoding="utf-8")
    mojo_match = re.search(
        r"^### `mojo`\n(.*?)(?=^## |\Z|^### )",
        install_source,
        re.MULTILINE | re.DOTALL,
    )
    assert mojo_match is not None
    mojo_section = mojo_match.group(1)
    # When: toolchain_facts resolves default and CPU-route gate tool predicates.
    facts = toolchain_facts(_ROOT)
    # Then: both predicates match spec/quality-gates.json and the mojo section uses facts only.
    assert expected_mixed != expected_cpu
    assert facts["mojo_cc"] == expected_mixed
    assert facts["mojo_cc_cpu"] == expected_cpu
    assert "{{fact:tool.mojo_cc_cpu}}" in mojo_section
    assert "{{fact:tool.mojo_cc}}" in mojo_section
    assert expected_mixed not in mojo_section
    assert expected_cpu not in mojo_section
    for literal in re.findall(r"\d+\.\d+(?:\.\d+)?", expected_mixed + " " + expected_cpu):
        assert literal not in mojo_section
