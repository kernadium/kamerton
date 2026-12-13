"""Firing checker/ceiling controls and their cheap registered-component wiring."""

import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_build.adapters import cpp
from kamerton_build.registry import BuildError
from kamerton_quality.gate_registry import QualityComponent, RegistryError, load_quality_components
from kamerton_quality.source_audit import source_budget_controls as controls
from kamerton_quality.source_audit.source_audit_cpp import CONTROL_PATHS

from tools.quality.tests.source_organization.source_budget_test_support import (
    BUDGETS,
    CPP_CONFIG,
    component,
)

_NATIVE_CONTROL_COUNT = 2
_SOURCE_ROOT = Path(__file__).resolve().parents[4]


def _registered_rocm_component(root: Path, identifier: str) -> QualityComponent:
    """Copy the actual owned toolchain input, not a fabricated SDK or configured receipt."""
    component = next(
        row
        for row in load_quality_components(_SOURCE_ROOT / "spec/quality-gates.json", _SOURCE_ROOT)
        if row.component_id == identifier
    )
    relative = Path("src/cpp/configuration/cmake/rocm_toolchain.cmake")
    destination = root / relative
    destination.parent.mkdir(parents=True)
    destination.write_bytes((_SOURCE_ROOT / relative).read_bytes())
    return component


def _registered_tidy_cache(root: Path, component: QualityComponent) -> Path:
    """Use the cache actually consumed by the registered lint build, not another profile."""
    command = next(command for command in component.gates["lint"] if "--build" in command)
    cache = root / command[command.index("--build") + 1] / "CMakeCache.txt"
    cache.parent.mkdir(parents=True)
    return cache


@pytest.mark.parametrize("identifier", ("cpp_hip", "cpp_kokkos"), ids=("hip", "kokkos"))
@pytest.mark.parametrize("alias", (False, True), ids=("selected-root", "selected-alias"))
def test_should_resolve_real_tidy_when_registered_rocm_checkout_has_no_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identifier: str, alias: bool
) -> None:
    # Given: actual registered source inputs and the real installed SDK, without CMake caches.
    component = _registered_rocm_component(tmp_path, identifier)
    installation = cpp.rocm_root(os.environ)
    selected = installation
    if alias:
        selected = tmp_path / "actual SDK alias"
        selected.symlink_to(installation, target_is_directory=True)
    monkeypatch.setenv("ROCM_PATH", str(selected))
    # When: source-budget controls resolve the same ordinary SDK-relative tool role.
    observed = controls.cpp_tidy_executable(tmp_path, component)
    # Then: no configured cache, compiler substitute or executable fixture is required.
    assert observed == str(installation / "lib/llvm/bin/clang-tidy")
    assert Path(observed).is_file()
    assert not (tmp_path / "build").exists()


@pytest.mark.parametrize(
    "override", ("", "relative", "missing"), ids=("empty", "relative", "absent")
)
def test_should_refuse_invalid_rocm_override_when_valid_cached_tidy_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    # Given: a former SDK cache binding but an invalid explicitly selected SDK root.
    component = _registered_rocm_component(tmp_path, "cpp_hip")
    cache = _registered_tidy_cache(tmp_path, component)
    cache.write_text(
        f"KAMERTON_CLANG_TIDY:FILEPATH={tmp_path}/former-sdk/lib/llvm/bin/clang-tidy\n"
    )
    monkeypatch.setenv(
        "ROCM_PATH", str(tmp_path / "missing") if override == "missing" else override
    )
    # When: resolving the ordinary source-budget checker host.
    # Then: the invalid override is refused.
    with pytest.raises(BuildError, match="ROCM_PATH"):
        controls.cpp_tidy_executable(tmp_path, component)
    # Then: a valid old cache cannot hide invalid or unavailable explicit placement.


@pytest.mark.parametrize(
    "field",
    ("KAMERTON_ROCM_ROOT", "KAMERTON_CLANG_TIDY", "CMAKE_CXX_COMPILER", "CMAKE_HIP_COMPILER"),
    ids=("sdk-root", "tidy", "cxx", "hip"),
)
def test_should_refuse_stale_cache_when_registered_rocm_host_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # Given: a real selected installation and one cached binding to a different existing path.
    component = _registered_rocm_component(tmp_path, "cpp_kokkos")
    monkeypatch.setenv("ROCM_PATH", str(cpp.rocm_root(os.environ)))
    cache = _registered_tidy_cache(tmp_path, component)
    cache.write_text(f"{field}:FILEPATH={tmp_path}\n")
    # When: source-budget controls compare the cached role to the actual selected SDK.
    # Then: the stale cache is refused.
    with pytest.raises(RegistryError, match="cached tool/root differs"):
        controls.cpp_tidy_executable(tmp_path, component)
    # Then: it cannot silently run the former tool or claim a changed root is configured.


def test_should_refuse_unknown_toolchain_when_cache_names_a_former_sdk_tool(
    tmp_path: Path,
) -> None:
    # Given: an ordinary registry-shaped row changed to an unowned toolchain.
    component = _registered_rocm_component(tmp_path, "cpp_hip")
    cache = _registered_tidy_cache(tmp_path, component)
    cache.write_text(
        f"KAMERTON_CLANG_TIDY:FILEPATH={tmp_path}/former-sdk/lib/llvm/bin/clang-tidy\n"
    )
    build = tuple(
        tuple(
            "-DCMAKE_TOOLCHAIN_FILE=unowned.cmake"
            if argument.startswith("-DCMAKE_TOOLCHAIN_FILE=")
            else argument
            for argument in command
        )
        for command in component.gates["build"]
    )
    component = replace(component, gates={**component.gates, "build": build})
    # When: selecting its source-budget checker.
    # Then: the unowned toolchain is refused.
    with pytest.raises(RegistryError, match="ROCm toolchain binding differs"):
        controls.cpp_tidy_executable(tmp_path, component)
    # Then: arbitrary toolchain files cannot acquire the owned SDK shortcut.


def test_should_refuse_escaped_compiler_when_rocm_directory_is_only_an_authored_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an invalid authored directory whose first required tool points outside it.
    component = _registered_rocm_component(tmp_path, "cpp_hip")
    directory = tmp_path / "invalid-sdk"
    compiler = directory / "lib/llvm/bin/clang++"
    compiler.parent.mkdir(parents=True)
    compiler.symlink_to((cpp.rocm_root(os.environ) / "lib/llvm/bin/clang++").resolve(strict=True))
    monkeypatch.setenv("ROCM_PATH", str(directory))
    # When: resolving the tool host, without executing or accepting this invalid SDK.
    # Then: the escaping compiler is refused.
    with pytest.raises(RegistryError, match="escapes ROCM_PATH"):
        controls.cpp_tidy_executable(tmp_path, component)
    # Then: an executable elsewhere cannot stand in for the selected installation's role.


def test_should_run_real_tidy_controls_when_default_sdk_resolution_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the caller-selected real SDK through an alias, with default-root lookup forbidden.
    installation = cpp.rocm_root(os.environ)
    component = _registered_rocm_component(tmp_path, "cpp_hip")
    alias = tmp_path / "selected SDK only"
    alias.symlink_to(installation, target_is_directory=True)
    monkeypatch.setenv("ROCM_PATH", str(alias))
    resolve = Path.resolve

    def reject_default(path: Path, strict: bool = False) -> Path:
        if path == cpp.DEFAULT_ROCM_ROOT:
            raise AssertionError("configured-only control attempted default SDK resolution")
        return resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", reject_default)
    for relative in ("src/cpp/.clang-tidy", *CONTROL_PATHS):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((_SOURCE_ROOT / relative).read_bytes())
    # When: actual source-budget fixtures execute on the selected installation's real tool.
    executable = controls.cpp_tidy_executable(tmp_path, component)
    controls.require_cpp_native_controls(tmp_path, executable, BUDGETS)
    # Then: the configured path needs no default installation, fake SDK or skipped control.
    assert Path(executable) == installation / "lib/llvm/bin/clang-tidy"


@pytest.mark.parametrize(
    ("language", "rule"),
    (
        pytest.param("python", "SOURCE_MODULE_SIZE", id="python-file"),
        pytest.param("python", "SOURCE_FUNCTION_SIZE", id="python-function"),
        pytest.param("python", "SOURCE_CLASS_SIZE", id="python-class"),
        pytest.param("python", "SOURCE_COMPLEXITY", id="python-complexity"),
        pytest.param("csharp", "SOURCE_MODULE_SIZE", id="csharp-file"),
        pytest.param("csharp", "SOURCE_FUNCTION_SIZE", id="csharp-function"),
        pytest.param("csharp", "SOURCE_CLASS_SIZE", id="csharp-class"),
        pytest.param("csharp", "SOURCE_COMPLEXITY", id="csharp-complexity"),
        pytest.param("rust", "SOURCE_MODULE_SIZE", id="rust-file"),
        pytest.param("rust", "SOURCE_FUNCTION_SIZE", id="rust-function"),
        pytest.param("rust", "SOURCE_CLASS_SIZE", id="rust-class"),
        pytest.param("rust", "SOURCE_COMPLEXITY", id="rust-complexity"),
        pytest.param("julia", "SOURCE_MODULE_SIZE", id="julia-file"),
        pytest.param("julia", "SOURCE_FUNCTION_SIZE", id="julia-function"),
        pytest.param("julia", "SOURCE_CLASS_SIZE", id="julia-class"),
        pytest.param("julia", "SOURCE_COMPLEXITY", id="julia-complexity"),
        pytest.param("mojo", "SOURCE_MODULE_SIZE", id="mojo-file"),
        pytest.param("mojo", "SOURCE_FUNCTION_SIZE", id="mojo-function"),
        pytest.param("mojo", "SOURCE_CLASS_SIZE", id="mojo-class"),
        pytest.param("mojo", "SOURCE_COMPLEXITY", id="mojo-complexity"),
        pytest.param("c", "SOURCE_MODULE_SIZE", id="c-file"),
        pytest.param("c", "SOURCE_FUNCTION_SIZE", id="c-function"),
        pytest.param("c", "SOURCE_CLASS_SIZE", id="c-class"),
        pytest.param("c", "SOURCE_COMPLEXITY", id="c-complexity"),
        pytest.param("cpp", "SOURCE_MODULE_SIZE", id="cpp-file"),
        pytest.param("cpp", "SOURCE_FUNCTION_SIZE", id="cpp-function"),
        pytest.param("cpp", "SOURCE_CLASS_SIZE", id="cpp-class"),
    ),
)
def test_should_fire_ceiling_when_actual_language_checker_reads_adjacent_violation(
    tmp_path: Path, language: str, rule: str
) -> None:
    # Given: A shared checker/ceiling pair; C++ control statements belong to its native control.
    # When: The production control passes clean input and requires the exact rule on its mutation.
    controls.require_checker_control(tmp_path, language, rule, BUDGETS)
    # Then: The control did not replace its registered ceiling with a fixture-specific threshold.
    assert (BUDGETS.function_lines, BUDGETS.mccabe) == (80, 10)


def test_should_reject_control_when_expected_rule_does_not_fire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A broken audit that accepts both clean and mutated source.
    monkeypatch.setitem(controls._AUDITS, "python", (".py", lambda *_args: []))
    # When: The existing checker/ceiling control tries to observe its planted violation.
    # Then: Silent non-firing cannot produce a registered passing result.
    with pytest.raises(RegistryError, match="violation did not fire: python/SOURCE_FUNCTION_SIZE"):
        controls.require_checker_control(tmp_path, "python", "SOURCE_FUNCTION_SIZE", BUDGETS)


@pytest.mark.parametrize(
    "language", (pytest.param("python", id="python"), pytest.param("cpp", id="cpp"))
)
def test_should_wire_each_component_when_shared_checker_controls_run_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str
) -> None:
    # Given: Two components with the same measurement profile and ceiling.
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        controls,
        "require_checker_control",
        lambda _directory, language, rule, _budgets: calls.append((language, rule)),
    )
    monkeypatch.setattr(controls, "require_python_native_control", lambda *_args: None)
    monkeypatch.setattr(controls, "cpp_tidy_executable", lambda *_args: "/configured/clang-tidy")
    monkeypatch.setattr(controls, "require_cpp_native_controls", lambda *_args: None)
    names = ("cpp_hip", "cpp_kokkos") if language == "cpp" else ("quality_tools", "smoke_harness")
    # When: The production registry wiring walks both consumers.
    result = controls.require_source_budget_controls(
        tmp_path, tuple(component(name, language) for name in names)
    )
    # Then: Every component exposes all four ceilings, while the four shared controls execute once.
    rules = (
        ("SOURCE_MODULE_SIZE", "SOURCE_FUNCTION_SIZE", "SOURCE_CLASS_SIZE")
        if language == "cpp"
        else tuple(controls.CEILINGS)
    )
    assert calls == [(language, rule) for rule in rules]
    wired = result["components"]
    assert isinstance(wired, dict)
    assert set(wired) == set(names)
    assert all(set(row) == set(controls.CEILINGS) for row in wired.values())
    assert result["checker_ceiling_count"] == len(rules)
    assert result["native_profile_count"] == 1


@pytest.mark.parametrize(
    "change",
    (
        pytest.param("clean", id="actual-enabled"),
        pytest.param("disabled", id="later-global-disable"),
        pytest.param("length", id="competing-physical-line-ceiling"),
        pytest.param("branches", id="wrong-control-ceiling"),
        pytest.param("parameter", id="unapproved-parameter-option"),
        pytest.param("warnings", id="not-warnings-as-errors"),
    ),
)
def test_should_bind_ordinary_configuration_when_native_controls_force_check_on(
    change: str,
) -> None:
    # Given: The ordinary config or one adjacent enablement/threshold mutation.
    config = CPP_CONFIG
    if change == "disabled":
        config = config.replace("  readability-*", "  readability-*,\n  -readability-function-size")
    elif change == "length":
        config += "  readability-function-size.LineThreshold: '80'\n"
    elif change == "branches":
        config = config.replace("'10'", "'11'")
    elif change == "parameter":
        config += "  readability-function-size.ParameterThreshold: '-1'\n"
    elif change == "warnings":
        config = config.replace("WarningsAsErrors: '*'", "WarningsAsErrors: ''")
    # When: Ordinary binding is validated independently of the negative's command flags.
    # Then: Only the enabled configuration with its sole 10-branch ceiling is admitted.
    if change == "clean":
        controls.require_cpp_configuration(config, BUDGETS)
    else:
        with pytest.raises(RegistryError, match=r"C\+\+ ordinary"):
            controls.require_cpp_configuration(config, BUDGETS)


@pytest.mark.parametrize(
    "diagnostic",
    (
        pytest.param("exact", id="expected-metric-and-ceiling"),
        pytest.param("crash", id="unrelated-nonzero"),
        pytest.param("wrong-rule", id="different-check"),
        pytest.param("wrong-ceiling", id="different-threshold"),
        pytest.param("wrong-metric", id="length-versus-branches"),
        pytest.param("zero", id="negative-returned-zero"),
    ),
)
def test_should_require_native_diagnostic_when_cpp_negative_returns(
    diagnostic: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The actual fixture interface and simulated native stdout/stderr, never a PASS receipt.
    config = tmp_path / "src/cpp/.clang-tidy"
    config.parent.mkdir(parents=True)
    config.write_text(CPP_CONFIG)
    calls: list[tuple[str, ...]] = []

    def process(command: tuple[str, ...], **_options: object) -> SimpleNamespace:
        calls.append(command)
        index = len(calls) - 1
        if index == 0:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        count, threshold, metric = 11, 10, "branches"
        rule = "other-check" if diagnostic == "wrong-rule" else "readability-function-size"
        threshold += diagnostic == "wrong-ceiling"
        metric = "lines" if diagnostic == "wrong-metric" else metric
        output = (
            "unrelated crash"
            if diagnostic == "crash"
            else f"error: function exceeds [{rule},-warnings-as-errors]\n"
            f"note: {count} {metric} (threshold {threshold})\n"
        )
        return SimpleNamespace(
            returncode=0 if diagnostic == "zero" else 1, stdout="", stderr=output
        )

    monkeypatch.setattr(subprocess, "run", process)
    # When: The production native-control path checks exit, rule, metric and actual ceiling.
    # Then: A generic failure cannot stand in for the planted exact diagnostic.
    if diagnostic == "exact":
        controls.require_cpp_native_controls(tmp_path, "/configured/clang-tidy", BUDGETS)
        assert len(calls) == _NATIVE_CONTROL_COUNT
        assert all(command[0] == "/configured/clang-tidy" for command in calls)
    else:
        with pytest.raises(RegistryError, match="native source-budget control failed"):
            controls.require_cpp_native_controls(tmp_path, "/configured/clang-tidy", BUDGETS)
