"""Public parser, exact-child environment and native dependency-closure HOST checks."""

from __future__ import annotations

import fcntl
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, NoReturn, cast

import pytest
from kamerton_benchmark.cli import _create_parser
from kamerton_benchmark.machine.exclusive_gpu import has_exclusive_gpu_lease
from kamerton_build import cli, doctor, execution
from kamerton_build.adapters import load
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import bootstrap

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.shared_tools.shared_tools_support import quality_environment

_USAGE = 2
_PREREQUISITE = 3
_INCOMPLETE = 6


@pytest.mark.parametrize(
    "arguments",
    (
        pytest.param(["--full", "--engine", "rust_educational"], id="full-engine-filter"),
        pytest.param(["--changed", "--family", "rust"], id="changed-family-filter"),
        pytest.param(["--full", "--route", "cpu"], id="full-route-filter"),
        pytest.param(["--full", "--development-state", "build/state.json"], id="release-state"),
        pytest.param(["--full", "--development-output", "build/check"], id="release-dev-output"),
        pytest.param(
            ["--changed", "--release-output", "build/check"], id="development-release-output"
        ),
        pytest.param(["--development-state", "build/state.json"], id="scoped-state"),
        pytest.param(["--generated", "--development-output", "build/check"], id="generated-output"),
        pytest.param(["--full", "--changed"], id="contradictory-modes"),
        pytest.param(["--full", "--release-output", "build/check"], id="missing-comparison"),
    ),
)
def test_should_refuse_contradictory_modes_before_execution_when_integrated_scope_is_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    # Given: source-only metadata and an execution seam that cannot be reached.
    repository(tmp_path)

    def unexpected(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("invalid check modes reached host or command execution")

    monkeypatch.setattr(execution, "selected_quality_host", unexpected)
    monkeypatch.setattr(execution, "run_verification", unexpected)
    # When: conflicting state, output, scope or comparison options enter the public parser.
    code = cli.main(["check", *arguments, "--repository-root", str(tmp_path), "--json"])
    envelope = json.loads(capsys.readouterr().out)
    # Then: the stable usage failure is structured and does not execute any verification mode.
    assert code == _USAGE and envelope["exit_code"] == _USAGE
    assert envelope["status"] == "failed" and envelope["errors"]


@pytest.mark.parametrize(
    "structured", [pytest.param(False, id="plain"), pytest.param(True, id="json")]
)
@pytest.mark.parametrize(
    "arguments",
    [pytest.param(["--help"], id="top-help"), pytest.param(["plan", "--help"], id="plan-help")],
)
def test_should_render_benchmark_help_when_public_help_is_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    structured: bool,
    arguments: list[str],
) -> None:
    # Given: source metadata and a native parser delegation seam, not an engine launch.
    repository(tmp_path)

    def help_only(_registry: Registry, values: list[str], *, structured: bool) -> NoReturn:
        del structured
        _create_parser().parse_args(values)
        pytest.fail("a help request must exit in the real benchmark parser")

    monkeypatch.setattr(execution, "benchmark", help_only)
    argv = [
        "bench",
        "--repository-root",
        str(tmp_path),
        *(["--json"] if structured else []),
        *arguments,
    ]
    # When: the public command receives top-level or subcommand benchmark help.
    assert cli.main(argv) == 0
    output = capsys.readouterr().out
    # Then: actual benchmark usage replaces front-door help, preserving JSON help framing.
    help_text = json.loads(output)["data"]["help"] if structured else output
    assert "kamerton-benchmark" in help_text
    assert "--plan" in help_text if arguments[0] == "plan" else "readiness" in help_text
    assert "inspect tools without installing" not in help_text


def test_should_fetch_native_targets_and_dev_dependencies_when_setup_is_prepared() -> None:
    # Given: actual Rust registered targets and Mojo's native formatter manifest.
    registry = Registry.load(ROOT)
    rust = registry.select(None, "rust_educational")[0]
    # When: setup derives dependency preparation from the native command/Makefile records.
    commands = load("rust").setup_commands(rust, registry)
    mojo = load("mojo").setup_commands(registry.select("mojo", None)[0], registry)
    # Then: Cargo fetch covers each declared target/test closure; setup does not compile Rust.
    assert {command[-1] for command in commands} == {
        "x86_64-unknown-linux-gnu",
        "wasm32-unknown-unknown",
        "src/rust/Cargo.toml",
        "src/rust/wasm/Cargo.toml",
    }
    assert all(
        command[:4] == ["cargo", "+" + registry.version("rust"), "fetch", "--locked"]
        for command in commands
    )
    assert all("build" not in command and "--offline" not in command for command in commands)
    assert mojo[0][-1] == "verify-max-toolchain"
    assert mojo[1][-1] == "src/rust/ryu-js-ffi/Cargo.toml"
    assert mojo[1][:4] == ["cargo", "+" + registry.version("rust"), "fetch", "--locked"]


@pytest.mark.parametrize(
    "arguments,command",
    [
        pytest.param(["plan", "--plan", "plan.json"], "plan", id="plan"),
        pytest.param(["queue", "list"], "queue.list", id="queue"),
        pytest.param(["watch", "--jsonl"], "watch", id="watch-jsonl"),
        pytest.param(["readiness"], "readiness", id="readiness"),
        pytest.param(["run", "--dry-run"], "run", id="run"),
        pytest.param(["report", "--bundle", "result"], "report", id="report"),
        pytest.param(["verify", "--bundle", "result"], "verify", id="verify"),
    ],
)
def test_should_preserve_native_subcommand_parsing_when_bench_replaces_the_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str], command: str
) -> None:
    # Given: a captured exec boundary and actual native parser, without queue or device work.
    registry = repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    parsed: list[str] = []

    class DelegatedError(Exception):
        pass

    def replace(_host: str, argv: list[str], _environment: dict[str, str]) -> NoReturn:
        parsed.append(_create_parser().parse_args(argv[3:]).command_name)
        raise DelegatedError

    monkeypatch.setattr(os, "execve", replace)
    monkeypatch.setattr(os, "chdir", lambda _path: None)
    # When: the real front-door delegation forms its final native argv.
    with pytest.raises(DelegatedError):
        execution.benchmark(registry, arguments, structured=False)
    # Then: every native command receives the same accepted option placement.
    assert parsed == [command]


@pytest.mark.parametrize(
    "lease_case",
    ["held", "not_held", "shared_mode", "has_slot"],
    ids=("exclusive", "unheld", "shared", "slot"),
)
def test_should_recheck_the_wrappers_lease_when_bench_replaces_the_front_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lease_case: str
) -> None:
    # Given: a private lock fixture. No GPU or shared machine lock is involved.
    registry = repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    lock_path = tmp_path / "gpu.lock"
    monkeypatch.setenv("KAMERTON_GPU_AUTHORITY", str(lock_path))
    monkeypatch.setenv(
        "KAMERTON_GPU_RUN_MODE", "shared" if lease_case == "shared_mode" else "exclusive"
    )
    monkeypatch.delenv("KAMERTON_GPU_SLOT", raising=False)
    if lease_case == "has_slot":
        monkeypatch.setenv("KAMERTON_GPU_SLOT", "1")
    observed: list[bool] = []

    def inspect_harness(_host: str, _argv: list[str], child: dict[str, str]) -> NoReturn:
        observed.append(has_exclusive_gpu_lease(environ=child))
        raise SystemExit(0)

    monkeypatch.setattr(os, "execve", inspect_harness)
    monkeypatch.setattr(os, "chdir", lambda _path: None)
    with lock_path.open("xb") as descriptor:
        os.set_inheritable(descriptor.fileno(), True)
        if lease_case != "not_held":
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # When: only the benchmark coordinator is handed this execution environment.
        with pytest.raises(SystemExit, match="0"):
            execution.benchmark(registry, ["observe-session-runtime"], structured=True)
    # Then: only a real, exclusive, unrestricted holder qualifies; engines never inherit the path.
    assert observed == [lease_case == "held"]
    assert "KAMERTON_GPU_AUTHORITY" not in execution.environment(root=tmp_path)


@pytest.mark.parametrize(
    "family",
    [
        pytest.param("rust", id="missing-cargo-operand"),
        pytest.param("mojo", id="missing-native-manifest"),
    ],
)
def test_should_refuse_incomplete_native_fetch_recipe_when_source_operand_is_missing(
    tmp_path: Path, family: str
) -> None:
    # Given: one real native setup input whose required declaration is removed.
    registry = repository(tmp_path)
    row = dict(registry.select(family, None)[0])
    if family == "rust":
        row["gates"] = {
            "build": [["cargo", "+" + registry.version("rust"), "build", "--manifest-path"]]
        }
    else:
        makefile = tmp_path / "src/mojo/Makefile"
        makefile.write_text(
            makefile.read_text().replace("FORMATTER_SHIM_MANIFEST :=", "MISSING_SHIM :=")
        )
    # When: setup derives the actual source-owned fetch command.
    with pytest.raises(BuildError) as caught:
        load(family).setup_commands(row, registry)
    # Then: a recipe defect is input failure, not setup success or native execution.
    assert caught.value.code == _USAGE
    assert "repair" in str(caught.value)


def test_should_include_every_component_when_unscoped_check_selects_its_roster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: actual registered components and fake already-admitted SDK cache locators.
    registry = repository(tmp_path)
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: tmp_path)
    # When: full-roster and CPU-engine scoped checks select native executor inputs.
    full, identifiers = execution._selected_components(
        registry, registry.select(None, None), "check"
    )
    scoped, _scope = execution._selected_components(
        registry, registry.select(None, "rust_educational"), "check"
    )
    # Then: no component is omitted globally, and an unselected GPU probe is not launched by scope.
    assert {row.component_id for row in full} == {
        row["component_id"] for row in registry.components
    }
    assert "hardware_limits_native" in identifiers
    assert "hardware_limits_native" not in {row.component_id for row in scoped}
    assert {row.component_id for row in scoped} == {"rust_educational"}
    assert not set(registry.configuration["shared_components"]) & {
        row.component_id for row in scoped
    }


@pytest.mark.parametrize(
    "family",
    [
        pytest.param("python", id="python"),
        pytest.param("rust", id="rust"),
        pytest.param("dotnet", id="dotnet"),
        pytest.param("cpp", id="cpp"),
        pytest.param("julia", id="julia"),
        pytest.param("mojo", id="mojo"),
    ],
)
def test_should_emit_only_family_and_declared_shared_folders_when_sparse_checkout_is_listed(
    family: str,
) -> None:
    # Given: actual ownership and native dependency declarations.
    registry = Registry.load(ROOT)
    # When: the family folder closure is rendered without using checkout presence as a guess.
    paths = registry.closure(family)
    # Then: every cone entry is a real directory, with no unrelated language source or history.
    assert all((ROOT / path).is_dir() for path in paths)
    julia_bridge_support = "src/cpp/configuration/cmake"
    if family == "julia":
        assert julia_bridge_support in paths
    for other in ("python", "rust", "dotnet", "cpp", "julia", "mojo"):
        if other != family and not (family == "mojo" and other == "rust"):
            assert not any(
                (path.startswith("src/" + other + "/") or path == "src/" + other)
                and not (family == "julia" and path == julia_bridge_support)
                for path in paths
            )
    assert not any(path.startswith("docs/evidence") for path in paths)
    assert "src/python/shared" in paths if family == "python" else "canonical-reference" in paths


def test_should_use_engine_owner_prefix_when_additional_owned_directory_is_declared(
    tmp_path: Path,
) -> None:
    # Given: a family ownership row outside its coarse component root.
    registry = repository(tmp_path)
    path = tmp_path / "spec/source-ownership.json"
    document = json.loads(path.read_text())
    document["entries"].append({"path": "family-support/rust", "owner": "engine:rust_educational"})
    path.write_text(json.dumps(document))
    # When: the ownership-derived family closure is selected.
    selected = registry.closure("rust")
    # Then: engine:<id> is honored, without granting every shared language directory.
    assert "family-support/rust" in selected
    assert "src/julia" not in selected and "src/dotnet" not in selected


def test_should_pass_the_tuning_store_and_phase_when_a_saved_tuning_route_is_launched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a caller that names a saved-tuning store and phase, and a captured subprocess.
    monkeypatch.setenv("KAMERTON_TUNING_STORE", "/absolute/tuning-store")
    monkeypatch.setenv("KAMERTON_TUNING_PHASE", "replay")
    observed: list[dict[str, Any]] = []

    def child(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        observed.append(cast(dict[str, Any], options["env"]))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", child)
    # When: native execution dispatches the child through its cleared environment.
    assert execution.run_command(tmp_path, ["true"]) == 0
    # Then: both reach the child, which the harness needs to bind declared tuning roots.
    assert observed[0]["KAMERTON_TUNING_STORE"] == "/absolute/tuning-store"
    assert observed[0]["KAMERTON_TUNING_PHASE"] == "replay"


def test_should_print_exact_environment_and_argv_when_native_child_is_dispatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: common ambient overrides and a captured subprocess, never a build.
    for name in ("CMAKE_PREFIX_PATH", "LD_LIBRARY_PATH", "RUSTFLAGS", "MAKEFLAGS"):
        monkeypatch.setenv(name, "poisoned")
    monkeypatch.setenv("KAMERTON_SOURCE_COMMIT", "a" * 40)
    monkeypatch.setenv("KAMERTON_SOURCE_TREE", "b" * 40)
    observed: list[tuple[list[str], dict[str, Any]]] = []

    def child(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        observed.append((command, options))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", child)
    command = ["julia", "--project=project with spaces", "-e", "println(1)"]
    # When: native execution prints and dispatches the final command.
    assert execution.run_command(tmp_path, command) == 0
    output = capsys.readouterr()
    # Then: replaying its shell-quoted env prefix reproduces the exact child, not caller overrides.
    environment = cast(dict[str, str], observed[0][1]["env"])
    assert shlex.split(output.err.strip()[2:]) == [
        "env",
        "-i",
        *(f"{key}={value}" for key, value in sorted(environment.items())),
        *command,
    ]
    assert not {"CMAKE_PREFIX_PATH", "LD_LIBRARY_PATH", "RUSTFLAGS", "MAKEFLAGS"} & set(environment)
    assert "JULIA_DEPOT_PATH" not in environment  # only Julia rows receive their depots
    assert environment["KAMERTON_SOURCE_COMMIT"] == "a" * 40
    assert environment["KAMERTON_SOURCE_TREE"] == "b" * 40
    assert output.out == ""


@pytest.mark.parametrize(
    "output",
    [
        pytest.param("debug text\n{}", id="stdout-pollution"),
        pytest.param("{}", id="missing-fields"),
        pytest.param('{"data":[],"errors":[]}', id="wrong-data-shape"),
    ],
)
def test_should_print_final_reentry_options_when_quality_child_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], output: str
) -> None:
    # Given: a captured quality host that crashes before producing an envelope.
    registry = repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    observed: list[list[str]] = []

    def child(command: list[str], **_options: object) -> subprocess.CompletedProcess[str]:
        observed.append(command)
        return subprocess.CompletedProcess(command, 17, output)

    monkeypatch.setattr(subprocess, "run", child)
    # When: re-entry receives a real non-JSON child failure shape.
    with pytest.raises(BuildError) as caught:
        execution.dispatch_quality_host(registry, ["test", "--engine", "rust_educational"])
    # Then: printed argv includes final root/JSON flags and the fix points at that failed child.
    line = shlex.split(capsys.readouterr().err.strip()[2:])
    assert line[-len(observed[0]) :] == observed[0]
    assert "--json" in observed[0] and observed[0][-2:] == ["--repository-root", str(tmp_path)]
    assert caught.value.code == 1 and "exited 17" in str(caught.value)
    assert "run setup" not in str(caught.value)


@pytest.mark.parametrize(
    "family,variable,value",
    [
        pytest.param("dotnet", "DOTNET_CLI_TELEMETRY_OPTOUT", "1", id="dotnet"),
        pytest.param("mojo", "MODULAR_TELEMETRY_ENABLED", "false", id="mojo-sdk-not-max-serve"),
        pytest.param("julia", "JULIA_PKG_SERVER", "", id="pkg-server-not-all-telemetry"),
    ],
)
def test_should_report_adapter_owned_telemetry_preference_when_doctor_inspects_a_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, variable: str, value: str
) -> None:
    # Given: an explicit native-family telemetry request and no actual tool probe.
    registry = repository(tmp_path)
    monkeypatch.setenv(variable, value)
    monkeypatch.setattr(doctor, "_probe", lambda *_args: (True, registry.version(family)))
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fake/tool")
    before = dict(os.environ)
    # When: doctor delegates observation to that language adapter.
    report = doctor.inspect(registry, registry.select(family, None))
    selected = next(row for row in report["toolchains"] if row["family"] == family)
    # Then: the actual preference and vendor-scoped instruction are retained, never silently set.
    assert selected["telemetry_setting"] == value
    assert variable in selected["telemetry"]
    assert dict(os.environ) == before and report["telemetry_changed"] is False


def test_should_use_incomplete_checkout_exit_when_doctor_selection_is_sparse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a selected family absent from an otherwise readable checkout.
    repository(tmp_path)
    (tmp_path / "src/rust").rename(tmp_path / "parked-rust")
    monkeypatch.setattr(doctor, "_probe", lambda *_args: (True, "Python 3.14.7"))
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fake/tool")
    # When: plain doctor reports that selection.
    code = cli.main(["doctor", "--engine", "rust_educational", "--repository-root", str(tmp_path)])
    # Then: the stable incomplete-checkout class and actual sparse fix are visible without JSON.
    assert code == _INCOMPLETE
    assert "Expand sparse checkout" in capsys.readouterr().err


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(KeyError("frontdoor"), id="key"),
        pytest.param(TypeError("bad shape"), id="type"),
        pytest.param(IndexError("short argv"), id="index"),
    ],
)
def test_should_name_tool_failure_when_unclassified_data_error_reaches_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: Exception,
) -> None:
    # Given: an internal dispatch defect without a known input-file boundary.
    repository(tmp_path)

    def broken(*_args: object) -> dict[str, Any]:
        raise failure

    monkeypatch.setattr(cli, "_dispatch", broken)
    # When: the public command converts the tool failure to its stable envelope.
    code = cli.main(["list", "--repository-root", str(tmp_path), "--json"])
    data = json.loads(capsys.readouterr().out)
    # Then: no unrelated registry is blamed and the tool defect stays a failed command.
    assert code == 1
    assert "report the tool failure" in data["errors"][0]["message"]
    assert "quality-gates.json" not in data["errors"][0]["message"]


def test_should_render_json_before_imports_when_inspection_python_is_too_old() -> None:
    # Given: a fresh process simulating an old interpreter before checkout imports.
    entry = ROOT / "tools/quality/src/kamerton_build/entry.py"
    code = (
        "import runpy,sys; sys.version_info=(3,10); "
        "sys.argv=['entry','doctor','--json']; "
        f"runpy.run_path({str(entry)!r},run_name='__main__')"
    )
    # When: the real entry-point minimum-version branch is executed.
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True, check=False
    )
    # Then: failure remains versioned JSON with an installation fix, not a traceback.
    assert result.returncode == _PREREQUISITE
    envelope = json.loads(result.stdout)
    assert (
        envelope["exit_code"] == _PREREQUISITE
        and "install Python" in envelope["errors"][0]["message"]
    )
