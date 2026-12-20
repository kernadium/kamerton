"""The doctor names what a default shell lacks: Kokkos_ROOT for the Kokkos rows, mblack for Mojo.

Component-scoped tools (the browser of the Rust WebAssembly tests) are required only for the rows
that run them.
"""

import json
from pathlib import Path

import pytest
from kamerton_build import cli, doctor, execution
from kamerton_build.adapters import dotnet_tools
from kamerton_build.prerequisites import host_prerequisites
from kamerton_build.registry import Registry
from kamerton_quality.development import development_runtime

from tools.quality.tests.build_frontdoor.build_frontdoor_support import (
    ROOT,
    matching_tool_versions,
    populate_fixture_rocm_sdk,
    repository,
)

_PREREQUISITE_EXIT = 3


def _matching_probes(registry: Registry, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every pinned probe reports its required version, so only the checked gap remains.

    The SDK's analyzer is probed at the standard ROCm location: ROCM_PATH relocation has its own
    tests (test_cpp_rocm_location.py), so a caller's ROCM_PATH must not move it here.
    """
    monkeypatch.delenv("ROCM_PATH", raising=False)
    fixture_rocm = populate_fixture_rocm_sdk(registry.root / ".fixture-rocm")
    monkeypatch.setattr("kamerton_build.rocm_environment.DEFAULT_ROCM_ROOT", fixture_rocm)
    fixture_cargo = registry.root / ".fixture-cargo"
    fixture_rustup = registry.root / ".fixture-rustup"
    fixture_cargo.mkdir(exist_ok=True)
    fixture_rustup.mkdir(exist_ok=True)
    monkeypatch.setenv("CARGO_HOME", fixture_cargo.as_posix())
    monkeypatch.setenv("RUSTUP_HOME", fixture_rustup.as_posix())
    versions = {
        **matching_tool_versions(registry),
        "cmake": f"cmake version {registry.version('cpp')}",
        "julia": f"julia version {registry.version('julia')}",
        "mojo": f"Mojo {registry.version('mojo')}",
        "rustup": f"cargo {registry.version('rust')}",
    }

    def probe(argv: list[str], _root: str) -> tuple[bool, str]:
        if "--dump-dom" in argv:
            return True, "<html><head></head><body></body></html>"
        if argv == ["hipconfig", "--rocmpath"]:
            return True, fixture_rocm.as_posix()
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
        lambda name: None if name in host_prerequisites.BROWSER_CANDIDATES else "/fixture/tool",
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


def test_should_name_version_mismatch_and_omit_empty_missing_when_plain_doctor_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: Mojo tools present on PATH where only cc has an older version (GCC 13.3).
    registry = repository(tmp_path)
    fixture_rocm = populate_fixture_rocm_sdk(tmp_path / ".fixture-rocm")
    monkeypatch.delenv("ROCM_PATH", raising=False)
    versions = {
        **matching_tool_versions(registry),
        "cc": "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0",
        "mojo": f"Mojo {registry.version('mojo')}",
        "rustup": f"cargo {registry.version('rust')}",
    }

    def probe(argv: list[str], _root: str) -> tuple[bool, str]:
        if argv == ["hipconfig", "--rocmpath"]:
            return True, fixture_rocm.as_posix()
        if argv[:2] == ["rustup", "run"]:
            return True, f"cargo {registry.version('rust')}"
        if argv[0] == "rustup":
            return True, "rustup 1.29.3 (edbc831ce 2026-11-02)"
        return True, versions.get(argv[0], f"Python {registry.version('python')}.10")

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    # When: plain doctor inspects Mojo.
    code = cli.main(["doctor", "--engine", "mojo", "--repository-root", str(tmp_path)])
    message = capsys.readouterr().err
    # Then: the error names cc's required and observed versions and prints no empty Missing field.
    expected_cc = registry.configuration["families"]["mojo"]["tool_versions"]["cc"]
    assert code == _PREREQUISITE_EXIT
    assert f"Mismatched: cc (required {expected_cc}, observed 13.3.0)" in message
    assert "Missing:" not in message


def test_should_skip_broken_snap_shim_and_accept_non_snap_browser_when_probing_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: chromium-browser fails like a container snap shim while chromium works at 157.0.0.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.delenv("KAMERTON_CHROMIUM_BIN", raising=False)
    base_probe = doctor._probe

    def probe(argv: list[str], root: str) -> tuple[bool, str]:
        if argv[0] == "chromium-browser":
            return False, "cannot run snap inside container"
        if argv[0] == "chromium":
            if "--dump-dom" in argv:
                return True, "<html><head></head><body></body></html>"
            return True, "Chromium 157.0.7000.1"
        return base_probe(argv, root)

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    # When: doctor inspects rust_educational.
    report = doctor.inspect(registry, registry.select(None, "rust_educational"))
    rust = next(row for row in report["toolchains"] if row["family"] == "rust")
    # Then: doctor selects chromium, reports ready, and rejects empty KAMERTON_CHROMIUM_BIN.
    assert rust["status"] == "ready"
    assert rust["tool_versions"]["chromium-browser"]["executable"] == "chromium"
    monkeypatch.setenv("KAMERTON_CHROMIUM_BIN", "")
    refused = doctor.inspect(registry, registry.select(None, "rust_educational"))
    refused_rust = next(row for row in refused["toolchains"] if row["family"] == "rust")
    assert refused_rust["status"] == "missing_or_mismatched"
    assert "chromium-browser" in refused_rust["missing_tools"]


def test_should_resolve_non_snap_browser_when_development_runtime_observes_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a repository checkout with spec/quality-gates.json and a fake browser configured
    # via KAMERTON_CHROMIUM_BIN, plus an isolated directory lacking spec/quality-gates.json.
    repo_root = tmp_path / "repo"
    repository(repo_root)
    marker = tmp_path / "launched-without-floor"
    browser = tmp_path / "fake-chrome"
    browser.write_text(
        '#!/bin/sh\nif [ "$1" = "--version" ]; then echo \'Chromium 158.0.1.0\'; '
        f"else : > '{marker}' && echo '<html><head></head><body></body></html>'; fi\n",
        encoding="utf-8",
    )
    browser.chmod(0o755)
    monkeypatch.setenv("KAMERTON_CHROMIUM_BIN", str(browser))
    no_rules = tmp_path / "no-rules"
    no_rules.mkdir()
    # When: development_runtime probes without spec/quality-gates.json, then with it.
    with pytest.raises(development_runtime.RequiredRuntimeError, match=r"quality-gates\.json"):
        development_runtime._observed_version(no_rules, ("chromium-browser", "--version"))
    assert not marker.exists()
    observed = development_runtime._observed_version(repo_root, ("chromium-browser", "--version"))
    # Then: missing rule file refuses without launching; valid repo returns resolved version.
    assert observed == "Chromium 158.0.1.0"
    assert marker.exists()


def test_should_enforce_rust_homes_and_route_prerequisites_when_doctor_inspects_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: matching tool probes, empty HOME without Rust folders, and absent ROCM_PATH.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    monkeypatch.delenv("CARGO_HOME", raising=False)
    monkeypatch.delenv("RUSTUP_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "missing-rocm"))
    # When: doctor inspects rust_educational without Rust homes and julia with/without --route cpu.
    rust_report = doctor.inspect(registry, registry.select(None, "rust_educational"))
    rust_row = next(row for row in rust_report["toolchains"] if row["family"] == "rust")
    julia_mixed = doctor.inspect(registry, registry.select(None, "julia"))
    julia_mixed_row = next(row for row in julia_mixed["toolchains"] if row["family"] == "julia")
    julia_cpu = doctor.inspect(registry, registry.select(None, "julia"), route="cpu")
    julia_cpu_row = next(row for row in julia_cpu["toolchains"] if row["family"] == "julia")
    # Then: absent Rust folders fail doctor; mixed Julia requires ROCm while --route cpu does not.
    assert rust_row["status"] == "missing_or_mismatched"
    assert any("CARGO_HOME" in item for item in rust_row["missing_prerequisites"])
    assert julia_mixed_row["status"] == "missing_or_mismatched"
    assert any("ROCM_PATH" in item for item in julia_mixed_row["missing_prerequisites"])
    assert julia_cpu_row["status"] == "ready"


def test_should_require_cmake_and_ninja_for_mixed_julia_only_when_doctor_inspects_julia(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: matching probes and every tool except cmake and ninja.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.setattr(
        "kamerton_build.doctor.shutil.which",
        lambda name: None if name in {"cmake", "ninja"} else "/fixture/tool",
    )
    # When: doctor inspects mixed Julia vs CPU-only Julia.
    mixed = doctor.inspect(registry, registry.select(None, "julia"))
    cpu_only = doctor.inspect(registry, registry.select(None, "julia"), route="cpu")
    mixed_row = next(row for row in mixed["toolchains"] if row["family"] == "julia")
    cpu_row = next(row for row in cpu_only["toolchains"] if row["family"] == "julia")
    # Then: mixed Julia fails naming cmake and ninja while --route cpu passes without them.
    assert mixed_row["status"] == "missing_or_mismatched"
    assert any("cmake" in item for item in mixed_row["missing_prerequisites"])
    assert any("ninja" in item for item in mixed_row["missing_prerequisites"])
    assert cpu_row["status"] == "ready"


def test_should_allow_empty_csharpier_cache_and_reject_corrupt_cache_when_doctor_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout with the real .NET tool manifest and an empty vs corrupt shared cache.
    registry = repository(tmp_path)
    (tmp_path / ".config").mkdir(exist_ok=True)
    for rel in (dotnet_tools.MANIFEST, dotnet_tools.DEPENDENCY_LIST):
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    shared = tmp_path / "shared-tools"
    monkeypatch.setattr("kamerton_build.shared_tools.SHARED_TOOLS_ROOT", shared)
    monkeypatch.setattr(doctor, "_probe", lambda *_args: (True, registry.version("dotnet")))
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    # When: doctor inspects dotnet with an empty cache, then with a corrupt cached package.
    empty_report = doctor.inspect(registry, registry.select("dotnet", None))
    empty_row = next(row for row in empty_report["toolchains"] if row["family"] == "dotnet")
    offline_dir = shared / dotnet_tools.OFFLINE_FOLDER
    offline_dir.mkdir(parents=True)
    (offline_dir / "csharpier.1.4.2.nupkg").write_bytes(b"corrupt")
    corrupt_report = doctor.inspect(registry, registry.select("dotnet", None))
    corrupt_row = next(row for row in corrupt_report["toolchains"] if row["family"] == "dotnet")
    # Then: empty cache never blocks setup; corrupt cached bytes fail doctor read-only.
    assert empty_row["status"] == "ready"
    assert (
        "missing_will_download_in_setup" in empty_row["csharpier_packages"]["csharpier.1.4.2.nupkg"]
    )
    assert corrupt_row["status"] == "missing_or_mismatched"
    assert any("differs from the reviewed" in item for item in corrupt_row["missing_prerequisites"])
