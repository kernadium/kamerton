"""Native dispatch tests use explicit subprocess seams, never build or GPU evidence."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import NoReturn
from xml.etree import ElementTree

import pytest
from kamerton_benchmark.cli import _create_parser
from kamerton_benchmark.compiler_inputs import dotnet_source_inputs
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_build import changed_components, cli, execution, generate, native_rows
from kamerton_build.adapters import load
from kamerton_build.registry import BuildError, Registry
from kamerton_quality.coverage_rust import coverage_rust_environment

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.shared_tools.shared_tools_support import quality_environment

_USAGE = 2
_PREREQUISITE = 3
_UNIMPLEMENTED = 5
_STALE = 4


def test_should_block_implicit_download_when_offline_environment_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: ambient pip/network overrides.
    monkeypatch.setenv("PIP_INDEX_URL", "https://untrusted.invalid")
    monkeypatch.setenv("PYTHONPATH", "untrusted")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nonexistent")
    monkeypatch.setenv("MAKEFLAGS", "-n")
    # When: check and setup environments are independently constructed.
    offline = execution.environment(root=tmp_path)
    online = execution.environment(root=tmp_path, setup=True)
    # Then: checks are offline and only setup can resolve package downloads.
    assert offline["PIP_NO_INDEX"] == "1" and offline["CARGO_NET_OFFLINE"] == "true"
    assert offline["JULIA_PKG_OFFLINE"] == "true"
    assert "PIP_INDEX_URL" not in offline and offline["PYTHONPATH"] != "untrusted"
    assert "PIP_NO_INDEX" not in online and "CARGO_NET_OFFLINE" not in online
    assert offline["NUGET_PACKAGES"].startswith(str(tmp_path))
    # Only Julia rows receive depots: the work folder's own, then the shared package depot.
    assert "JULIA_DEPOT_PATH" not in offline
    assert offline["PYTEST_ADDOPTS"] == "" and "MAKEFLAGS" not in offline
    for family, name in (
        ("rust", "RUSTFLAGS"),
        ("dotnet", "VSTEST_TESTCASEFILTER"),
        ("cpp", "CXXFLAGS"),
    ):
        guard = getattr(load(family), "require_environment", None)
        assert guard is not None
        with pytest.raises(ValueError):
            guard({name: "poisoned"})


@pytest.mark.parametrize("setup", [pytest.param(False, id="check"), pytest.param(True, id="setup")])
def test_should_turn_mojo_and_max_telemetry_off_when_the_caller_turns_it_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: bool
) -> None:
    # Given: a caller whose shell asks the Mojo SDK and MAX to send usage reports
    monkeypatch.setenv("MODULAR_TELEMETRY_ENABLED", "true")
    monkeypatch.setenv("MAX_SERVE_DISABLE_TELEMETRY", "0")
    # When: a native child environment is built
    child = execution.environment(root=tmp_path, setup=setup)
    # Then: both switches are off, whatever the caller said
    assert child["MODULAR_TELEMETRY_ENABLED"] == "false"
    assert child["MAX_SERVE_DISABLE_TELEMETRY"] == "1"


def test_should_forward_answer_placement_when_native_child_environment_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: explicit physical data placement, not an engine or numerical override.
    external = str(tmp_path / "external-answers")
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", external)
    # When: both native environment hops use their actual common owner.
    first = execution.environment(root=tmp_path)
    with monkeypatch.context() as child:
        child.setattr("os.environ", first)
        second = execution.environment(root=tmp_path)
    # Then: the exact location survives, while native offline/isolation policy stays owned.
    assert first["KAMERTON_ANSWERS_ROOT"] == second["KAMERTON_ANSWERS_ROOT"] == external
    assert first["CARGO_NET_OFFLINE"] == second["CARGO_NET_OFFLINE"] == "true"


@pytest.mark.parametrize(
    "family,command",
    [
        pytest.param("rust", ["cargo", "+1.98.1", "test", "--locked"], id="rust"),
        pytest.param("dotnet", ["dotnet", "build", "project.csproj"], id="dotnet"),
        pytest.param("python", ["pip", "install", "unlocked"], id="python"),
        pytest.param("julia", ["julia", "--project=project"], id="julia"),
        pytest.param("cpp", ["curl", "--output", "build/tool"], id="cpp"),
        pytest.param("mojo", ["unsupported-native-wrapper"], id="mojo"),
    ],
)
def test_should_refuse_unsafe_check_when_native_offline_contract_is_missing(
    family: str, command: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an unsafe command shape for one language adapter.
    adapter = load(family)
    launched: list[object] = []
    monkeypatch.setattr(subprocess, "run", lambda *args, **_kwargs: launched.append(args))
    # When: command validation runs before child creation.
    with pytest.raises(ValueError):
        adapter.validate(command, Registry.load(ROOT).version(family))
    # Then: no command was launched by validation.
    assert launched == []


def test_should_detect_planted_pin_drift_when_registered_argv_is_stale() -> None:
    # Given: unchanged registered argv and a deliberately wrong native requirement.
    registry = Registry.load(ROOT)
    command = registry.select(None, "rust_educational")[0]["gates"]["build"][0]
    # When: the adapter validates the mismatched native pin.
    with pytest.raises(ValueError, match="pin differs"):
        load("rust").validate(command, "0.0.0-planted-drift")
    # Then: the unchanged native requirement accepts the same argv.
    load("rust").validate(command, registry.version("rust"))


def test_should_keep_dotnet_closure_offline_when_registered_commands_are_selected() -> None:
    # Given: the registered .NET project/solution closure, not installed build proof.
    registry = Registry.load(ROOT)

    def solution_projects(solution_relative: str) -> set[str]:
        solution = ROOT / solution_relative
        base = solution.parent.relative_to(ROOT)
        return {
            (base / element.attrib["Path"]).as_posix()
            for element in ElementTree.parse(solution).getroot().iter("Project")
        }

    # When: its native restore/build/project closure is inspected.
    for row in registry.select("dotnet", None):
        builds = row["gates"]["build"]
        expected = {command[2] for command in row["gates"]["test"]}
        # Then: the registered solution build covers every test project without implicit restore.
        assert builds and all(command[:2] == ["dotnet", "build"] for command in builds)
        assert all("--no-restore" in command for command in builds)
        built_projects: set[str] = set()
        for command in builds:
            if command[2].endswith(".slnx"):
                built_projects.update(solution_projects(command[2]))
            else:
                built_projects.add(command[2])
        assert expected <= built_projects
        # Setup restores those exact build roots; the local tools are restored apart, from their
        # reviewed packages (test_dotnet_tool_restore.py).
        restores = load("dotnet").setup_commands(row, registry)
        assert all(command[:2] == ["dotnet", "restore"] for command in restores)
        assert {command[2] for command in restores} == {command[2] for command in builds}
        for gate in ("lint", "typecheck"):
            assert all("--no-restore" in command for command in row["gates"][gate])
            assert all(command[2].endswith((".csproj", ".slnx")) for command in row["gates"][gate])
        # CSharpier checks the layout root once and restores nothing; every other format row is
        # dotnet format on an engine-scoped solution, without restore.
        csharpier, *format_rows = row["gates"]["format"]
        assert csharpier == ["dotnet", "csharpier", "check", "src/dotnet"]
        assert all(command[:2] == ["dotnet", "format"] for command in format_rows)
        assert all("--no-restore" in command for command in format_rows)
        assert all(command[3].endswith(".slnx") for command in format_rows)
        formats: set[str] = set()
        for command in format_rows:
            formats.update(solution_projects(command[3]))
        assert all(path.endswith(".csproj") for path in formats)
        assert expected <= formats
        unselected = (
            "Kamerton.Optimized"
            if row["component_id"] == "dotnet_educational"
            else "Kamerton.Educational"
        )
        assert not any(unselected in path for path in formats)


def _capture_logged_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    observed: list[list[str]] = []
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )

    def capture(
        _root: Path, command: list[str], inputs: object, log_stem: Path, _lease: object = None
    ) -> int:
        assert inputs == {} and log_stem.parent.parent == tmp_path / "build/quality/command-logs"
        observed.append(command)
        return 0

    monkeypatch.setattr(native_rows, "run_logged", capture)
    return observed


def test_should_reuse_native_executor_when_selected_tests_are_dispatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: native command execution is explicitly replaced by a HOST test seam.
    registry = repository(tmp_path)
    observed = _capture_logged_commands(tmp_path, monkeypatch)
    # When: run_families executes only the selected registered rows through the seam.
    result = execution.native(registry, registry.select(None, "rust_educational"), "test", "cpu")
    # Then: only the actual engine-producing test recipe delegates to the registered builder.
    commands = registry.select(None, "rust_educational")[0]["gates"]["test"]
    assert len(observed) == len(commands)
    for index, (actual, declared) in enumerate(zip(observed, commands, strict=True)):
        if "--all-targets" in declared and "kamerton-educational" in declared:
            assert actual[-4:] == [
                "kamerton_build.adapters.rust_source_build",
                "rust_educational",
                "test",
                str(index),
            ]
            assert actual[:2] == [
                "/usr/bin/env",
                "PYTHONPATH=canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src",
            ]
        else:
            assert actual == declared
    assert result["scope"] == ["rust_educational"] and result["release_evidence"] is False
    assert capsys.readouterr().out == ""
    # The only output is this invocation's (here empty) per-command log folder.
    logs = Path(result["command_logs"])
    assert set((tmp_path / "build").rglob("*")) == {logs, logs.parent, logs.parent.parent}


@pytest.mark.parametrize(
    "accepted",
    (pytest.param(True, id="declared-closure"), pytest.param(False, id="refused-closure")),
)
def test_should_check_actual_dotnet_inputs_when_any_native_child_is_to_be_launched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool
) -> None:
    # Given: the real public row selection, with explicit source and child-execution seams.
    registry = repository(tmp_path)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    checked: list[list[str]] = []
    launched: list[list[str]] = []

    def source_inputs(root: Path, projects: list[str]) -> tuple[str, ...]:
        assert root == tmp_path
        checked.append(projects)
        if not accepted:
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "authored closure refusal")
        return ()

    def solution_inputs(root: Path, solution: str) -> tuple[str, ...]:
        assert root == tmp_path
        checked.append([solution])
        if not accepted:
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "authored closure refusal")
        return ()

    def capture(
        _root: Path, command: list[str], _inputs: object, _log: Path, _lease: object = None
    ) -> int:
        assert len(checked) == 1
        launched.append(command)
        return 0

    monkeypatch.setattr(dotnet_source_inputs, "dotnet_project_inputs", source_inputs)
    monkeypatch.setattr(dotnet_source_inputs, "dotnet_solution_inputs", solution_inputs)
    monkeypatch.setattr(native_rows, "run_logged", capture)
    # When: the normal public build uses the same owner as immutable benchmark replay.
    rows = registry.select(None, "dotnet_educational")
    if accepted:
        execution.native(registry, rows, "build", "cpu")
    else:
        with pytest.raises(BuildError, match="authored closure refusal"):
            execution.native(registry, rows, "build", "cpu")
    # Then: every actual project is checked once, before any process or embedded payload exists.
    assert checked == [sorted({command[2] for command in rows[0]["gates"]["build"]})]
    assert bool(launched) is accepted


@pytest.mark.parametrize("ambient_scratch", (False, True), ids=("absent", "caller-owned"))
def test_should_isolate_qualification_captures_when_native_tests_share_ordered_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ambient_scratch: bool
) -> None:
    # Given: real registered commands with captured child execution, not numerical evidence.
    registry = repository(tmp_path)
    caller_scratch = tmp_path / "caller-scratch"
    caller_scratch.mkdir()
    (caller_scratch / "retained").write_bytes(b"caller-owned")
    monkeypatch.delenv("TMPDIR", raising=False)
    if ambient_scratch:
        monkeypatch.setenv("TMPDIR", str(caller_scratch))
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    observed: list[Path] = []

    def capture(
        _root: Path,
        _command: list[str],
        inputs: dict[str, str],
        log_stem: Path,
        _lease: object = None,
    ) -> int:
        scratch = Path(inputs["TMPDIR"])
        assert scratch.is_absolute() and scratch.is_dir()
        assert scratch.parent == log_stem.parent and scratch != caller_scratch
        observed.append(scratch)
        return 0

    monkeypatch.setattr(native_rows, "run_logged", capture)
    # When: two native invocations select the same ordered qualification rows.
    command_count = len(registry.select(None, "rust_optimized")[0]["gates"]["test"])
    for _run in range(2):
        execution.native(registry, registry.select(None, "rust_optimized"), "test", "cpu")
    # Then: rows share exactly their own run's scratch and neither invocation reuses the other.
    first, second = observed[0], observed[command_count]
    assert observed == [first] * command_count + [second] * command_count
    assert first != second
    assert set(caller_scratch.iterdir()) == {caller_scratch / "retained"}
    assert (caller_scratch / "retained").read_bytes() == b"caller-owned"


def test_should_deduplicate_shared_gate_when_scoped_check_uses_native_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: explicit fake child outcomes, never a claimed real check.
    registry = repository(tmp_path)
    observed = _capture_logged_commands(tmp_path, monkeypatch)
    monkeypatch.setattr(execution, "_global_checks", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(changed_components, "changed_shared", lambda *_args: set())
    # When: one engine uses the native executor against an explicit test-owned comparison ref.
    result = execution.native(
        registry,
        registry.select(None, "rust_educational"),
        "check",
        None,
        execution.NativeOptions("fixture-base"),
    )
    # Then: duplication runs once without launching unrelated full shared suites.
    duplicates = [command for command in observed if "kamerton_quality.duplication" in command]
    assert len(duplicates) == 1 and result["scope"] == ["rust_educational"]
    assert duplicates[0][-2:] == ["--comparison-ref", "fixture-base"]
    assert "dotnet_educational" not in result["scope"]


def test_should_refuse_native_failure_when_child_did_not_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a synthetic failed native child.
    registry = repository(tmp_path)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(native_rows, "run_logged", lambda *_args, **_kwargs: 7)
    # When: the native executor reports failure.
    with pytest.raises(BuildError) as caught:
        execution.native(registry, registry.select(None, "rust_educational"), "build", None)
    # Then: the check does not claim success or advance a baseline.
    assert caught.value.code == 1


@pytest.mark.parametrize(
    "argv,code",
    [
        pytest.param(["check", "--full"], _USAGE, id="full-missing-output"),
        pytest.param(["check", "--changed"], _USAGE, id="changed-missing-output"),
        pytest.param(["clean"], _UNIMPLEMENTED, id="clean"),
        pytest.param(
            ["build", "--engine", "python_iree", "--route", "cpu"], _USAGE, id="unsplit-mixed-route"
        ),
        pytest.param(
            ["build", "--engine", "rust_educational"], _PREREQUISITE, id="missing-environment"
        ),
        pytest.param(["not-a-command"], _USAGE, id="unknown-command"),
    ],
)
def test_should_return_honest_refusal_when_operation_is_unavailable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], code: int
) -> None:
    # Given: no installed fixture venv, an unsplit mixed row, and a retained result file.
    repository(tmp_path)
    registry_path = tmp_path / "spec/quality-gates.json"
    registry_document = json.loads(registry_path.read_text())
    iree = next(
        row for row in registry_document["components"] if row["component_id"] == "python_iree"
    )
    iree["development"].pop("command_routes", None)
    iree["development"].pop("standalone_cpu_gates", None)
    registry_path.write_text(json.dumps(registry_document))
    retained = tmp_path / "result.json"
    retained.write_text("must survive")
    # When: the public command encounters an unsupported or missing prerequisite.
    observed = cli.main([*argv, "--repository-root", str(tmp_path), "--json"])
    envelope = json.loads(capsys.readouterr().out)
    # Then: the fixed exit class matches and no data was cleaned or downloaded.
    assert observed == code and envelope["status"] == "failed"
    assert retained.read_text() == "must survive"
    assert not (tmp_path / ".venv").exists()


def test_should_preserve_child_envelope_when_quality_host_is_reentered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an explicit fake host, not an interpreter or build receipt.
    registry = repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    observed: list[list[str]] = []

    def capture(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        observed.append(command)
        return subprocess.CompletedProcess(command, 0, '{"data":{"native":"result"},"errors":[]}')

    monkeypatch.setattr("kamerton_build.execution.subprocess.run", capture)
    # When: the parent dispatches without mixing child JSON/log streams.
    result = execution.dispatch_quality_host(registry, ["test", "--engine", "rust_educational"])
    # Then: one native result survives and the repository root is absolute.
    assert result == {"native": "result"}
    assert observed[0][-2:] == ["--repository-root", str(tmp_path)]


def test_should_delegate_benchmark_parser_when_public_bench_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an explicit exec seam; no benchmark engine or machine lock is touched.
    registry = repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    observed: list[list[str]] = []

    class DelegatedError(Exception):
        pass

    def replace_process(_host: str, argv: list[str], _env: dict[str, str]) -> NoReturn:
        observed.append(argv)
        raise DelegatedError

    monkeypatch.setattr("kamerton_build.execution.os.execve", replace_process)
    monkeypatch.setattr("kamerton_build.execution.os.chdir", lambda _path: None)
    # When: bench hands its arguments to the native parser.
    with pytest.raises(DelegatedError):
        execution.benchmark(registry, ["plan", "--plan", "plan.json"], structured=True)
    # Then: the actual native parser accepts the final delegated argv without reordering.
    parsed = _create_parser().parse_args(observed[0][3:])
    assert parsed.command_name == "plan" and parsed.plan == Path("plan.json")
    assert observed[0][2] == "kamerton_benchmark"
    assert observed[0][-1] == "--json"


def test_should_allow_registry_maintenance_when_generated_meaning_is_unchanged(
    tmp_path: Path,
) -> None:
    # Given: otherwise current generated files.
    registry = repository(tmp_path)
    before = generate.products(registry)
    source = tmp_path / "spec/quality-gates.json"
    changed = json.loads(source.read_text())
    changed["frontdoor"]["families"]["rust"]["telemetry"] += " changed fixture"
    source.write_text(json.dumps(changed))
    # When: the actual changed registry is reloaded and its generated outputs are checked.
    maintained = Registry.load(tmp_path)
    generate.verify(maintained)
    # Then: unchanged generated meaning passes without a duplicate registry byte fingerprint.
    assert generate.products(maintained) == before


def test_should_fire_planted_native_pin_control_when_public_check_is_used(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a real registered argv and the matching native pin in a private fixture.
    repository(tmp_path)
    arguments = [
        "check",
        "--generated",
        "--engine",
        "rust_educational",
        "--repository-root",
        str(tmp_path),
        "--json",
    ]
    assert cli.main(arguments) == 0
    capsys.readouterr()
    pin = tmp_path / "src/rust/rust-toolchain.toml"
    pin.write_text(pin.read_text().replace('channel = "1.100.1"', 'channel = "0.0.0-planted"'))
    # When: only the native pin drifts; registered argv and generated files stay unchanged.
    code = cli.main(arguments)
    envelope = json.loads(capsys.readouterr().out)
    # Then: the public check fails specifically on the drift before any tool/download.
    assert code == _PREREQUISITE
    assert "pin differs" in envelope["errors"][0]["message"]
    assert not (tmp_path / ".venv").exists()


def test_should_refuse_sparse_global_check_when_other_component_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the selected engine exists but a whole-tree global component is absent.
    registry = repository(tmp_path)
    (tmp_path / "src/cpp/kokkos").rename(tmp_path / "parked-kokkos")
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    # When: scoped check reaches its whole-tree shared requirements.
    with pytest.raises(BuildError, match="not_checked_out"):
        execution.native(
            registry,
            registry.select(None, "rust_educational"),
            "check",
            None,
            execution.NativeOptions("fixture-base"),
        )
    # Then: missing source is not credited as a global check pass.
    assert not (tmp_path / "build").exists()
