"""Ordinary SDK location wiring; no fixture here claims an SDK or numerical qualification."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from kamerton_build import doctor
from kamerton_build.adapters import cpp
from kamerton_build.registry import BuildError, Registry
from kamerton_quality.coverage_cpp import coverage_cpp_environment
from kamerton_smoke.cpp_build_inputs import retained_text
from kamerton_smoke.cpp_configure_inputs import configure_file_evidence

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_TOOLCHAIN = ROOT / "src/cpp/configuration/cmake/rocm_toolchain.cmake"


def _configure(directory: Path, sdk: str | None, *extra: str) -> subprocess.CompletedProcess[str]:
    # An authored no-language project observes CMake path/cache behavior, not a fake compiler.
    directory.mkdir(exist_ok=True)
    (directory / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(LocationWiring NONE)\n"
    )
    build = directory / "build"
    query = build / ".cmake/api/v1/query"
    query.mkdir(parents=True, exist_ok=True)
    (query / "cmakeFiles-v1").touch()
    environment = {name: value for name, value in os.environ.items() if name != "ROCM_PATH"}
    if sdk is not None:
        environment["ROCM_PATH"] = sdk
    return subprocess.run(
        [
            str(fixture_executable("cmake")),
            "-S",
            str(directory),
            "-B",
            str(build),
            "-G",
            "Ninja",
            f"-DCMAKE_TOOLCHAIN_FILE={_TOOLCHAIN}",
            f"-DCMAKE_MAKE_PROGRAM={fixture_executable('ninja')}",
            *extra,
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _cache(build_directory: Path) -> dict[str, str]:
    return {
        line.split(":", 1)[0]: line.split("=", 1)[1]
        for line in (build_directory / "CMakeCache.txt").read_text().splitlines()
        if line and not line.startswith(("#", "//")) and ":" in line and "=" in line
    }


def _configure_reactant_bridge(
    directory: Path, sdk: str, *extra: str
) -> subprocess.CompletedProcess[str]:
    """Configure the real host-only bridge; no target is built or GPU operation executed."""
    source = directory / "src/julia/Kamerton/deps/reactant_hip_target"
    source.mkdir(parents=True, exist_ok=True)
    for name in ("CMakeLists.txt", "target.cpp"):
        (source / name).write_bytes(
            (ROOT / "src/julia/Kamerton/deps/reactant_hip_target" / name).read_bytes()
        )
    toolchain = directory / "src/cpp/configuration/cmake/rocm_toolchain.cmake"
    toolchain.parent.mkdir(parents=True, exist_ok=True)
    toolchain.write_bytes(_TOOLCHAIN.read_bytes())
    config = directory / "src/cpp/.clang-tidy"
    config.write_bytes((ROOT / "src/cpp/.clang-tidy").read_bytes())
    build = directory / "build/reactant-hip-target"
    query = build / ".cmake/api/v1/query"
    query.mkdir(parents=True, exist_ok=True)
    (query / "cmakeFiles-v1").touch()
    row = Registry.load(ROOT).select(None, "julia")[0]
    (configure,) = (
        argv
        for argv in row["gates"]["build"]
        if argv[:3] == ["cmake", "-S", "src/julia/Kamerton/deps/reactant_hip_target"]
    )
    return subprocess.run(
        [
            str(fixture_executable("cmake")),
            *configure[1:],
            f"-DCMAKE_MAKE_PROGRAM={fixture_executable('ninja')}",
            *extra,
        ],
        cwd=directory,
        env={**os.environ, "ROCM_PATH": sdk},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@pytest.mark.parametrize("alias", (False, True), ids=("selected-root", "selected-alias"))
def test_should_bind_reactant_roles_to_one_sdk_when_registered_configuration_reads_it(
    tmp_path: Path, alias: bool
) -> None:
    # Given: the actually selected installed SDK, never an unconditional default installation.
    root = cpp.rocm_root(os.environ)
    selected = tmp_path / "sdk-alias"
    selected.symlink_to(root, target_is_directory=True)
    # When: actual registered configuration reads the host bridge and existing toolchain.
    completed = _configure_reactant_bridge(tmp_path, str(selected if alias else root))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    build = tmp_path / "build/reactant-hip-target"
    cache = _cache(build)
    # Then: selected roles and exact toolchain bytes are consumed, not merely declared in argv.
    assert cache["KAMERTON_ROCM_ROOT"] == str(root)
    assert Path(cache["CMAKE_CXX_COMPILER"]).resolve(strict=True) == (
        root / "lib/llvm/bin/clang++"
    ).resolve(strict=True)
    assert Path(cache["KAMERTON_CLANG_TIDY"]).resolve(strict=True) == (
        root / "lib/llvm/bin/clang-tidy"
    ).resolve(strict=True)
    assert Path(cache["HIP_INCLUDE_DIRECTORY"]).resolve(strict=True) == (root / "include").resolve(
        strict=True
    )
    evidence = configure_file_evidence(build)
    inputs = json.loads(retained_text(evidence["inputs"]))
    toolchain = tmp_path / "src/cpp/configuration/cmake/rocm_toolchain.cmake"
    assert any(Path(row["path"]).resolve() == toolchain for row in inputs["inputs"])
    ninja = (build / "build.ninja").read_text()
    assert "reactant_hip_target_tidy" in ninja and str(root / "lib/llvm/bin/clang-tidy") in ninja
    assert "--header-filter=.*/src/julia/Kamerton/deps/reactant_hip_target/.*" in ninja
    assert (tmp_path / "src/julia/Kamerton/deps/reactant_hip_target/target.cpp").read_bytes() == (
        ROOT / "src/julia/Kamerton/deps/reactant_hip_target/target.cpp"
    ).read_bytes()


def _conflicting_reactant_selection(
    tmp_path: Path, root: Path, change: str
) -> tuple[str, tuple[str, ...]]:
    """The SDK root and extra cache arguments of one new selection that disagrees with the cache."""
    if change == "root":
        another = tmp_path / "another-sdk"
        another.mkdir()
        return str(another), ()
    if change == "compiler":
        return str(root), ("-DCMAKE_CXX_COMPILER=/unavailable/foreign/compiler",)
    if change == "tidy":
        return str(root), ("-DKAMERTON_CLANG_TIDY=/unavailable/foreign/clang-tidy",)
    headers = tmp_path / "foreign-headers"
    (headers / "hip").mkdir(parents=True)
    (headers / "hip/hip_runtime_api.h").write_text("synthetic foreign header, not an SDK")
    return str(root), (f"-DHIP_INCLUDE_DIRECTORY={headers}",)


@pytest.mark.parametrize(
    "change",
    ("root", "compiler", "headers", "tidy"),
    ids=("other-root", "other-compiler", "other-headers", "other-tidy"),
)
def test_should_refuse_reactant_cache_when_sdk_compiler_or_header_disagrees(
    tmp_path: Path, change: str
) -> None:
    # Given: a completed reactant configuration and one new selection that disagrees with it.
    root = cpp.rocm_root(os.environ)
    completed = _configure_reactant_bridge(tmp_path, str(root))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    sdk, extra = _conflicting_reactant_selection(tmp_path, root, change)
    # When: the bridge is configured again over the existing cache.
    refused = _configure_reactant_bridge(tmp_path, sdk, *extra)
    # Then: the existing cache identity cannot silently override the explicit new selection.
    assert refused.returncode != 0 and "ROCM_PATH" in refused.stderr


@pytest.mark.parametrize(
    "sdk",
    ("", "relative", "/unavailable/reactant-sdk", "/invalid:preload"),
    ids=("empty", "relative", "unavailable", "preload-separator"),
)
def test_should_refuse_reactant_configuration_when_sdk_selection_is_invalid(
    tmp_path: Path, sdk: str
) -> None:
    # Given: an SDK selection that is empty, relative, absent or unsafe for preloading.
    # When: the bridge is configured with it, before any compiler discovery.
    refused = _configure_reactant_bridge(tmp_path, sdk)
    # Then: the configuration names ROCM_PATH and fails.
    assert refused.returncode != 0 and "ROCM_PATH" in refused.stderr


@pytest.mark.parametrize(
    "separator",
    (" ", ":", "\t", "\v", "\f"),
    ids=("space", "colon", "tab", "vertical-tab", "form-feed"),
)
def test_should_refuse_reactant_configuration_when_sdk_path_has_a_preload_separator(
    tmp_path: Path, separator: str
) -> None:
    # Given: a real SDK alias that is filesystem-valid but whose original selection is not
    # preload-safe.
    alias = tmp_path / f"sdk{separator}alias"
    alias.symlink_to(cpp.rocm_root(os.environ), target_is_directory=True)
    # When: the bridge is configured through that alias.
    refused = _configure_reactant_bridge(tmp_path, str(alias))
    # Then: the configuration fails on LD_PRELOAD before toolchain normalization.
    assert refused.returncode != 0 and "LD_PRELOAD" in refused.stderr


def test_should_bind_selected_paths_and_actual_interpreter_inputs_when_cmake_configures(
    tmp_path: Path,
) -> None:
    # Given: an existing directory at a different physical path, not a claimed working SDK.
    sdk = tmp_path / "SDK location with spaces"
    sdk.mkdir()
    project = tmp_path / "project"
    # When: real CMake reads the actual standard toolchain file, with no language/engine enabled.
    completed = _configure(
        project,
        str(sdk),
        "-DKAMERTON_ENABLE_HIP_HARD_SEAM=ON",
        "-DCMAKE_PREFIX_PATH=/independent/kokkos",
    )
    assert completed.returncode == 0, completed.stderr
    cache = _cache(project / "build")
    compiler = str(sdk / "lib/llvm/bin/clang++")
    # Then: every role/prefix uses that directory, and the existing File API reader retains it.
    assert cache["KAMERTON_ROCM_ROOT"] == str(sdk)
    assert cache["CMAKE_CXX_COMPILER"] == cache["CMAKE_HIP_COMPILER"] == compiler
    assert cache["KAMERTON_CLANG_TIDY"] == str(sdk / "lib/llvm/bin/clang-tidy")
    assert cache["CMAKE_PREFIX_PATH"] == f"/independent/kokkos;{sdk}"
    evidence = configure_file_evidence(project / "build")
    inputs = json.loads(retained_text(evidence["inputs"]))
    assert any(Path(row["path"]).resolve() == _TOOLCHAIN for row in inputs["inputs"])


def test_should_keep_default_sdk_when_no_override_is_supplied(tmp_path: Path) -> None:
    # Given: ordinary location selection with no explicit override.
    # When: the project is configured.
    result = _configure(tmp_path, None)
    # Then: the original system default is used, not an invented SDK/version.
    assert result.returncode == 0, result.stderr
    assert _cache(tmp_path / "build")["KAMERTON_ROCM_ROOT"] == str(
        cpp.DEFAULT_ROCM_ROOT.resolve(strict=True)
    )


def _override_command(tmp_path: Path, engine: str, entry: str) -> tuple[list[str], Path, Path]:
    """The configure command, its working directory and its build folder for one entry point."""
    source = tmp_path / "src/cpp" / engine
    source.mkdir(parents=True)
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(LocationWiring NONE)\n"
    )
    script = tmp_path / "src/cpp/configuration/cmake/rocm_toolchain.cmake"
    script.parent.mkdir(parents=True)
    script.write_bytes(_TOOLCHAIN.read_bytes())
    cmake = str(fixture_executable("cmake"))
    if entry == "registered":
        row = Registry.load(ROOT).select(None, "cpp_" + engine)[0]
        command = [cmake, *row["gates"]["build"][0][1:]]
        directory = tmp_path
        build = tmp_path / command[command.index("-B") + 1]
    else:
        (source / "CMakePresets.json").write_bytes(
            (ROOT / "src/cpp" / engine / "CMakePresets.json").read_bytes()
        )
        preset = "hip-gfx1151-hard-seam" if engine == "hip" else "rocm10-gfx1151-strict"
        command = [cmake, "--preset", preset]
        directory = source
        output = "hip-gfx1151-hard-seam" if engine == "hip" else "rocm10-gfx1151-strict-clang24"
        build = tmp_path / "build" / ("cpp-" + engine) / output
    command.append(f"-DCMAKE_MAKE_PROGRAM={fixture_executable('ninja')}")
    return command, directory, build


@pytest.mark.parametrize("engine", ["hip", "kokkos"], ids=["hip", "kokkos"])
@pytest.mark.parametrize("entry", ["registered", "preset"], ids=["registered", "preset"])
def test_should_apply_override_when_real_registered_or_preset_configuration_is_read(
    tmp_path: Path,
    engine: str,
    entry: str,
) -> None:
    # Given: actual configure inputs over an authored no-language project with the same layout.
    command, directory, build = _override_command(tmp_path, engine, entry)
    sdk = tmp_path / "different SDK directory"
    sdk.mkdir()
    # When: real CMake interprets unchanged public configure inputs; no SDK/engine is executed.
    completed = subprocess.run(
        command,
        cwd=directory,
        env={**os.environ, "ROCM_PATH": str(sdk)},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    # Then: neither an inherited preset nor registered literal silently replaces the selected root.
    assert completed.returncode == 0, completed.stderr
    cache = _cache(build)
    assert cache["KAMERTON_ROCM_ROOT"] == str(sdk)
    assert cache["CMAKE_CXX_COMPILER"] == str(sdk / "lib/llvm/bin/clang++")


def _explicit_location(tmp_path: Path, value: str) -> str:
    """Turn the symbolic bad values into a missing directory or a regular file."""
    if value == "missing":
        return str(tmp_path / "absent")
    if value == "not-directory":
        path = tmp_path / "file"
        path.touch()
        return str(path)
    return value


@pytest.mark.parametrize(
    "value",
    ["", "relative/sdk", "missing", "not-directory", "bad;path"],
    ids=["empty", "relative", "missing", "not-directory", "semicolon"],
)
def test_should_refuse_bad_explicit_location_when_a_default_sdk_still_exists(
    tmp_path: Path,
    value: str,
) -> None:
    # Given: an invalid explicit location while the installed default still exists.
    value = _explicit_location(tmp_path, value)
    # When: both ordinary owners read the location.
    # Then: both refuse instead of silently choosing the default.
    with pytest.raises(BuildError):
        cpp.rocm_root({"ROCM_PATH": value})
    result = _configure(tmp_path / "project", value)
    assert result.returncode != 0 and "ROCM_PATH" in result.stderr


def _conflicting_cache_request(tmp_path: Path, change: str) -> tuple[Path, Path, list[str]]:
    """The project, the SDK and the flags of a configure that conflicts with an earlier cache."""
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    project = tmp_path / "project"
    flags = ["-DKAMERTON_ENABLE_HIP_HARD_SEAM=ON"]
    if change == "root":
        assert _configure(project, str(sdk), *flags).returncode == 0
        sdk = tmp_path / "another-sdk"
        sdk.mkdir()
    else:
        role = "CXX" if change == "cxx" else "HIP"
        flags.append(f"-DCMAKE_{role}_COMPILER=/different/compiler")
    return project, sdk, flags


@pytest.mark.parametrize("change", ["root", "cxx", "hip"], ids=["other-root", "cxx", "hip"])
def test_should_refuse_configuration_when_cached_sdk_or_compiler_conflicts(
    tmp_path: Path, change: str
) -> None:
    # Given: a real completed CMake cache or an explicitly conflicting compiler role.
    project, sdk, flags = _conflicting_cache_request(tmp_path, change)
    # When: the project is configured again with the conflicting selection.
    result = _configure(project, str(sdk), *flags)
    # Then: no stale compiler or root is silently adopted; the repair is a fresh configure.
    assert result.returncode != 0 and "--fresh" in result.stderr


def test_should_keep_real_sdk_pins_when_doctor_uses_an_explicit_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an alternate spelling of the actual installed SDK, not a fabricated executable.
    registry = Registry.load(ROOT)
    selected = registry.select(None, "cpp_hip")
    before = doctor.inspect(registry, selected)
    original = next(row for row in before["toolchains"] if row["family"] == "cpp")
    alias = tmp_path / "actual SDK alias"
    alias.symlink_to(cpp.rocm_root(os.environ), target_is_directory=True)
    monkeypatch.setenv("ROCM_PATH", str(alias))
    # When: actual public doctor ownership probes its unchanged required versions/tools.
    report = doctor.inspect(registry, selected)
    row = next(row for row in report["toolchains"] if row["family"] == "cpp")
    analyzer = row["tool_versions"][cpp.DEFAULT_ROCM_CLANG_TIDY]
    # Then: the actual selected executable is visible and version checks still decide readiness.
    assert analyzer["executable"] == str(alias.resolve() / "lib/llvm/bin/clang-tidy")
    assert analyzer["matching"]
    assert row["required"] == original["required"]
    assert row["pin_source"] == original["pin_source"]
    assert row["probe"] == original["probe"]
    assert row["observed"] == original["observed"]
    for tool, version in row["tool_versions"].items():
        assert version["required"] == original["tool_versions"][tool]["required"]
        assert version["observed"] == original["tool_versions"][tool]["observed"]
        assert version["matching"] == original["tool_versions"][tool]["matching"]
    # An SDK alias neither supplies missing PATH tools nor changes their readiness diagnosis.
    assert row["missing_tools"] == original["missing_tools"]
    assert row["missing_environment"] == original["missing_environment"]
    assert row["status"] == original["status"]


def test_should_refuse_case_duplicates_and_tool_escape_when_command_access_must_not_widen(
    tmp_path: Path,
) -> None:
    # Given: a root collision and an SDK-relative executable escaping its selected directory.
    with pytest.raises(BuildError):
        cpp.rocm_root({"ROCM_PATH": str(tmp_path), "rocm_path": str(tmp_path)})
    target = tmp_path / "sdk/lib/llvm/bin"
    target.mkdir(parents=True)
    outside = tmp_path / "outside-tool"
    outside.touch()
    (target / "clang-tidy").symlink_to(outside)
    environment = {"ROCM_PATH": str(tmp_path / "sdk")}
    # When: the tool location is resolved for the escaping executable and the configure runs.
    # Then: tool location does not grant escape or arbitrary command replacement.
    with pytest.raises(BuildError, match="escapes"):
        cpp.tool_path(cpp.DEFAULT_ROCM_CLANG_TIDY, environment)
    result = _configure(tmp_path / "project", environment["ROCM_PATH"])
    assert result.returncode != 0 and "escapes ROCM_PATH" in result.stderr
    assert cpp.tool_path("clang-tidy", environment) == "clang-tidy"
    assert cpp.tool_path("/unrelated/tool", environment) == "/unrelated/tool"


def test_should_preserve_coverage_root_restriction_when_ordinary_location_is_selected(
    tmp_path: Path,
) -> None:
    # Given: an ordinary directory choice outside the coverage policy's fixed installation root.
    environment = {"ROCM_PATH": str(tmp_path)}
    assert cpp.rocm_root(environment) == tmp_path
    # When: the coverage environment authenticates that root.
    # Then: ordinary path support does not silently widen integrated coverage authentication.
    with pytest.raises(coverage_cpp_environment.CppSemanticOverrideError):
        coverage_cpp_environment.authenticate_rocm_root(environment)
