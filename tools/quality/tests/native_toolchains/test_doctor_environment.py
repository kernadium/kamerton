"""The doctor names what a default shell lacks: Kokkos_ROOT for the Kokkos rows, mblack for Mojo.

Component-scoped tools (the browser of the Rust WebAssembly tests) are required only for the rows
that run them.
"""

import json
from pathlib import Path

import pytest
from kamerton_build import cli, doctor, execution
from kamerton_build.registry import Registry

from tools.quality.tests.build_frontdoor.build_frontdoor_support import (
    ROOT,
    matching_tool_versions,
    repository,
)


def _matching_probes(registry: Registry, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every pinned probe reports its required version, so only the checked gap remains.

    The SDK's analyzer is probed at the standard ROCm location: ROCM_PATH relocation has its own
    tests (test_cpp_rocm_location.py), so a caller's ROCM_PATH must not move it here.
    """
    monkeypatch.delenv("ROCM_PATH", raising=False)
    versions = {
        **matching_tool_versions(registry),
        "cmake": f"cmake version {registry.version('cpp')}",
        "mojo": f"Mojo {registry.version('mojo')}",
        "rustup": f"cargo {registry.version('rust')}",
    }

    def probe(argv: list[str], _root: str) -> tuple[bool, str]:
        if argv[:2] == ["rustup", "run"]:
            return True, f"cargo {registry.version('rust')}"
        if argv[0] == "rustup":
            return True, "rustup 1.29.3 (edbc831ce 2026-11-02)"
        return True, versions.get(argv[0], f"Python {registry.version('python')}.10")

    monkeypatch.setattr(doctor, "_probe", probe)


@pytest.mark.parametrize(
    ("engine", "set_kokkos", "missing"),
    (
        ("cpp_kokkos", False, ["Kokkos_ROOT"]),
        ("cpp_kokkos", True, []),
        ("cpp_hip", False, []),
    ),
    ids=("kokkos-without-root", "kokkos-with-root", "hip-needs-no-kokkos"),
)
def test_should_name_missing_kokkos_root_when_the_doctor_inspects_kokkos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    set_kokkos: bool,
    missing: list[str],
) -> None:
    # Given: matching native probes, every tool on PATH, and Kokkos_ROOT set or not.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    if set_kokkos:
        monkeypatch.setenv("Kokkos_ROOT", str(tmp_path / "kokkos"))
    else:
        monkeypatch.delenv("Kokkos_ROOT", raising=False)
    # When: the doctor inspects one engine's native prerequisites.
    report = doctor.inspect(registry, registry.select(None, engine))
    cpp = next(row for row in report["toolchains"] if row["family"] == "cpp")
    # Then: only the Kokkos rows need Kokkos_ROOT, and a missing one is named with what to set.
    ready = not missing
    assert cpp["missing_environment"] == missing
    assert (cpp["status"] == "ready") is ready
    assert ("Set Kokkos_ROOT to the Kokkos install prefix" in cpp["fix"]) is not ready


def test_should_keep_kokkos_pair_when_the_front_door_builds_its_child_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: different explicit install prefixes for the ordinary HIP package pair.
    kokkos = str(tmp_path / "kokkos")
    kernels = str(tmp_path / "kokkos kernels")
    monkeypatch.setenv("Kokkos_ROOT", kokkos)
    monkeypatch.setenv("KokkosKernels_ROOT", kernels)
    # When: the front door builds the environment it re-enters its own host and runs rows with.
    child = execution.environment()
    # Then: the variable reaches them; without it the re-entered doctor refuses the Kokkos rows.
    assert child["Kokkos_ROOT"] == kokkos
    assert child["KokkosKernels_ROOT"] == kernels


def test_should_name_mblack_when_the_mojo_formatter_is_not_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: matching probes and every tool on PATH except the Mojo formatter.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.setattr(
        "kamerton_build.doctor.shutil.which",
        lambda name: None if name == "mblack" else "/fixture/tool",
    )
    # When: the doctor inspects the Mojo engine.
    report = doctor.inspect(registry, registry.select(None, "mojo"))
    mojo = next(row for row in report["toolchains"] if row["family"] == "mojo")
    # Then: mblack is reported missing by name.
    assert mojo["missing_tools"] == ["mblack"]
    assert mojo["status"] == "missing_or_mismatched"


def test_should_print_missing_environment_when_plain_doctor_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a Kokkos selection without Kokkos_ROOT and otherwise ready tools.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    monkeypatch.delenv("Kokkos_ROOT", raising=False)
    # When: the plain doctor runs.
    cli.main(["doctor", "--engine", "cpp_kokkos", "--repository-root", str(tmp_path)])
    message = capsys.readouterr().err
    # Then: the message names the variable and what to set it to.
    assert "Missing environment: Kokkos_ROOT" in message
    assert "Set Kokkos_ROOT to the Kokkos install prefix that CMake finds Kokkos under." in message


@pytest.mark.parametrize(
    ("family", "engine", "chromium_required"),
    (
        ("mojo", None, False),
        (None, "rust_burn", False),
        (None, "rust_educational", True),
        (None, "rust_optimized", True),
        ("rust", None, True),
    ),
    ids=(
        "mojo-pulls-in-rust-without-browser",
        "burn-runs-no-browser-test",
        "educational-browser-test",
        "optimized-browser-test",
        "whole-rust-family",
    ),
)
def test_should_require_chromium_only_when_a_selected_row_runs_the_browser_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str | None,
    engine: str | None,
    chromium_required: bool,
) -> None:
    # Given: matching probes and every tool on PATH except the browser.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.setattr(
        "kamerton_build.doctor.shutil.which",
        lambda name: None if name == "chromium-browser" else "/fixture/tool",
    )
    # When: the doctor inspects a selection whose rust toolchain is checked.
    report = doctor.inspect(registry, registry.select(family, engine))
    rust = next(row for row in report["toolchains"] if row["family"] == "rust")
    # Then: the browser is required, and its absence reported, only for its own components.
    assert ("chromium-browser" in rust["missing_tools"]) is chromium_required
    assert ("chromium-browser" in rust["tool_versions"]) is chromium_required


def test_should_scope_the_browser_to_the_exact_rows_when_registered_gates_run_it() -> None:
    # Given: the registered gates of every component.
    registry = Registry.load(ROOT)
    runners = {
        row["component_id"]
        for row in registry.components
        if "check-browser.mjs" in json.dumps(row.get("gates", {}))
    }
    # When: the doctor's component-scoped browser rows are read.
    scoped = {
        component
        for component, tools in doctor._COMPONENT_TOOLS.items()
        if "chromium-browser" in tools
    }
    # Then: they are the rows that run the browser check, and the family still lists the tool.
    assert scoped == runners
    assert "chromium-browser" in registry.configuration["families"]["rust"]["tools"]
