"""Julia suite activation, native launch environments and source-input controls."""

import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_build import gpu_authority, shared_tools
from kamerton_quality.coverage_cpp import coverage_cpp
from kamerton_quality.coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.coverage_julia import (
    coverage_julia,
    coverage_julia_bridge,
    coverage_julia_input,
)
from kamerton_quality.coverage_julia.coverage_julia_input import (
    JULIA_COMMAND_IDS,
    JULIA_ENVIRONMENT_ID,
    admitted_commands,
)


@pytest.mark.parametrize("registered", (False, True), ids=("other-engine", "julia"))
def test_should_select_exact_julia_suites_when_engine_registration_changes(
    registered: bool,
) -> None:
    # Given: the actual operative command declaration and a selected registry fixture.
    root = Path(__file__).resolve().parents[4]
    execution = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["execution"]
    engines = ("julia",) if registered else ("dotnet_educational",)
    verifier = {"id": "coverage_verify", "argv": ["verify", "--output-root", "out"]}
    # When: the existing command validator selects only registered components.
    observed = coverage_julia_input.with_julia_commands((verifier,), execution, engines)
    # Then: every selected suite is present exactly once, in protected collection order.
    assert tuple(row["id"] for row in observed[:-1]) == (JULIA_COMMAND_IDS if registered else ())
    assert observed[-1]["id"] == verifier["id"]
    for command in observed[:-1]:
        coverage_execution.require_runner_environment(command)


def _registered_build_row(root: Path, route: str) -> tuple[tuple[str, ...], dict[str, str]]:
    registry = json.loads((root / "spec/quality-gates.json").read_bytes())
    julia = next(row for row in registry["components"] if row["component_id"] == "julia")
    candidates = (
        julia["development"]["standalone_cpu_gates"]["build"]
        if route == "cpu"
        else julia["gates"]["build"]
    )
    expected_gate = "build-cpu" if route == "cpu" else "build"
    row = next(
        command
        for command in candidates
        if tuple(command[-2:]) == ("src/julia/Kamerton/quality.jl", expected_gate)
    )
    assert row[0] == "env"
    index = 1
    assignments: dict[str, str] = {}
    while "=" in row[index]:
        name, value = row[index].split("=", 1)
        assignments[name] = value
        index += 1
    assert row[index] == "julia"
    return tuple(row[index + 1 :]), assignments


def _stage_quality_registry(tmp_path: Path, root: Path) -> Path:
    target = tmp_path / "spec/quality-gates.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((root / "spec/quality-gates.json").read_bytes())
    return target


@pytest.mark.parametrize(
    ("command_id", "route"),
    (
        ("julia_cpu_blas_line_coverage", "cpu"),
        ("julia_reactant_cpu_line_coverage", "cpu"),
        ("julia_reactant_line_coverage", "rocm"),
    ),
    ids=("openblas", "reactant-cpu", "reactant-rocm"),
)
def test_should_launch_bound_native_host_when_a_provider_suite_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command_id: str, route: str
) -> None:
    # Given: the actual COV command and an activated exact host/closed native environment.
    root = Path(__file__).resolve().parents[4]
    _stage_quality_registry(tmp_path, root)
    expected_tail, expected_assignments = _registered_build_row(root, route)
    execution = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["execution"]
    command = next(row for row in admitted_commands(execution) if row["id"] == command_id)
    state = coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        {},
        False,
        julia_active=True,
        julia_host=tmp_path / "bound-julia",
        julia_environment={"JULIA_LOAD_PATH": "@:@stdlib"},
    )
    launched: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def complete(argv: tuple[str, ...], **kwargs: object) -> int:
        launched.append((argv, kwargs))
        return 0

    monkeypatch.setattr(coverage_julia_input, "run_forwarded", complete)
    for depot_route in shared_tools.JULIA_REACTANT_ROUTES:
        (tmp_path / depot_route).mkdir()
    monkeypatch.setattr(
        shared_tools,
        "julia_depot_path",
        lambda repo, *, reactant_route="cpu": str(repo / reactant_route),
    )
    # When: the existing outer dispatch validates and launches the protected command.
    observed_argv, exit_code = coverage_execution._launch_command(state, command)
    # Then: route precompile precedes the suite; both use the bound native host and registry rows.
    logical_argv = cast(list[str], command["argv"])
    assert observed_argv == tuple(logical_argv) and exit_code == 0
    precompile_and_suite = 2
    assert len(launched) == precompile_and_suite
    assert state.julia_host is not None
    assert launched[0][0] == (state.julia_host.as_posix(), *expected_tail)
    precompile_env = cast(dict[str, str], launched[0][1]["env"])
    for name, value in expected_assignments.items():
        assert precompile_env[name] == value
    assert precompile_env["JULIA_DEPOT_PATH"] == str(tmp_path / "cpu")
    assert precompile_env["KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND"] == route
    if route == "rocm":
        assert precompile_env[shared_tools.JULIA_ROCM_DEPOT_SETTING] == str(tmp_path / "rocm")
    else:
        assert shared_tools.JULIA_ROCM_DEPOT_SETTING not in precompile_env
    assert launched[1][0] == (state.julia_host.as_posix(), *logical_argv[1:])
    child = cast(dict[str, str], launched[1][1]["env"])
    assert child["JULIA_DEPOT_PATH"] == str(tmp_path / route)
    assert child["KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND"] == route
    assert child["JULIA_LOAD_PATH"] == "@:@stdlib"
    assert launched[1][1]["cwd"] == state.root


def _cold_julia_state(
    tmp_path: Path,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    log_directory: Path | None = None,
) -> coverage_execution._RunState:
    _stage_quality_registry(tmp_path, root)
    for depot_route in shared_tools.JULIA_REACTANT_ROUTES:
        (tmp_path / depot_route).mkdir(exist_ok=True)
    monkeypatch.setattr(
        shared_tools,
        "julia_depot_path",
        lambda repo, *, reactant_route="cpu": str(repo / reactant_route),
    )
    return coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        {},
        False,
        julia_active=True,
        julia_host=tmp_path / "bound-julia",
        julia_environment={"JULIA_LOAD_PATH": "@:@stdlib", "JULIA_PKG_OFFLINE": "true"},
        log_directory=log_directory,
    )


def test_should_precompile_cpu_once_and_rocm_separately_when_cold_julia_coverage_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the registered native Julia coverage commands on a cold state with route depots.
    root = Path(__file__).resolve().parents[4]
    cpu_tail, cpu_assignments = _registered_build_row(root, "cpu")
    rocm_tail, rocm_assignments = _registered_build_row(root, "rocm")
    execution = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["execution"]
    native_commands = [
        row
        for row in admitted_commands(execution)
        if row["id"] in coverage_julia_input.JULIA_NATIVE_PROCESS_COMMAND_IDS
    ]
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    state = _cold_julia_state(tmp_path, root, monkeypatch, log_directory=log_dir)
    launched: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def complete(argv: tuple[str, ...], **kwargs: object) -> int:
        launched.append((argv, kwargs))
        return 0

    monkeypatch.setattr(coverage_julia_input, "run_forwarded", complete)
    # When: every registered native Julia coverage command executes in declared order.
    for command in native_commands:
        _, exit_code = coverage_execution._launch_command(state, command)
        assert exit_code == 0
    # Then: CPU build-cpu runs once before clean, and ROCm build runs once before rocm_runtests.
    assert [argv[-2:] for argv, _ in launched] == [
        ("src/julia/Kamerton/quality.jl", "build-cpu"),
        ("src/julia/Kamerton/native_lcov.jl", "clean"),
        ("--project=src/julia/Kamerton", "src/julia/Kamerton/test/shared_runtests.jl"),
        ("--project=src/julia/Kamerton", "src/julia/Kamerton/test/reactant_host_runtests.jl"),
        ("src/julia/Kamerton/quality.jl", "build"),
        (
            "--project=src/julia/Kamerton/environments/reactant",
            "src/julia/Kamerton/test/reactant/rocm_runtests.jl",
        ),
        (
            "--project=src/julia/Kamerton/environments/reactant",
            "src/julia/Kamerton/test/calibrated/cpu_enzyme_runtests.jl",
        ),
        (
            "--project=src/julia/Kamerton/environments/reactant",
            "src/julia/Kamerton/test/reactant/runtests.jl",
        ),
        ("src/julia/Kamerton/native_lcov.jl", "build/coverage/julia/coverage.info"),
    ]
    assert state.julia_host is not None
    cpu_argv, cpu_kwargs = launched[0]
    rocm_argv, rocm_kwargs = launched[4]
    assert cpu_argv == (state.julia_host.as_posix(), *cpu_tail)
    assert rocm_argv == (state.julia_host.as_posix(), *rocm_tail)
    for precompile_argv in (cpu_argv, rocm_argv):
        assert "--depwarn=error" in precompile_argv
        assert "--compiled-modules=existing" in precompile_argv
        assert not any(token.startswith("--code-coverage") for token in precompile_argv)
    cpu_env = cast(dict[str, str], cpu_kwargs["env"])
    assert all(cpu_env[name] == value for name, value in cpu_assignments.items())
    assert cpu_env["JULIA_DEPOT_PATH"] == str(tmp_path / "cpu")
    assert shared_tools.JULIA_ROCM_DEPOT_SETTING not in cpu_env
    assert all(cpu_env.get(name) == "" for name in gpu_authority.HIDDEN_DEVICES)
    assert cpu_kwargs["log_stem"] == log_dir / "julia_coverage_clean.precompile-cpu"
    rocm_env = cast(dict[str, str], rocm_kwargs["env"])
    assert all(rocm_env[name] == value for name, value in rocm_assignments.items())
    assert rocm_env["JULIA_DEPOT_PATH"] == str(tmp_path / "cpu")
    assert rocm_env[shared_tools.JULIA_ROCM_DEPOT_SETTING] == str(tmp_path / "rocm")
    assert not any(name in rocm_env for name in gpu_authority.HIDDEN_DEVICES)
    assert rocm_kwargs["log_stem"] == log_dir / "julia_reactant_line_coverage.precompile-rocm"


@pytest.mark.parametrize(
    ("command_id", "route", "expected_gate"),
    (
        pytest.param("julia_coverage_clean", "cpu", "build-cpu", id="cpu-precompile-failure"),
        pytest.param("julia_reactant_line_coverage", "rocm", "build", id="rocm-precompile-failure"),
    ),
)
def test_should_refuse_coverage_command_when_route_precompile_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command_id: str,
    route: str,
    expected_gate: str,
) -> None:
    # Given: a cold coverage state where the route-local Julia precompile exits nonzero.
    root = Path(__file__).resolve().parents[4]
    failure_exit = 7
    execution = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["execution"]
    command = next(row for row in admitted_commands(execution) if row["id"] == command_id)
    state = _cold_julia_state(tmp_path, root, monkeypatch)
    launched: list[tuple[str, ...]] = []

    def fail_precompile(argv: tuple[str, ...], **_kwargs: object) -> int:
        launched.append(argv)
        return failure_exit

    monkeypatch.setattr(coverage_julia_input, "run_forwarded", fail_precompile)
    # When: the coverage command launches without a cached precompile for its route.
    observed_argv, exit_code = coverage_execution._launch_command(state, command)
    # Then: nonzero precompile exit propagates, suite never runs, and bad registry rows refuse.
    assert observed_argv == tuple(cast(list[str], command["argv"]))
    assert exit_code == failure_exit
    assert len(launched) == 1
    assert launched[0][-2:] == ("src/julia/Kamerton/quality.jl", expected_gate)
    assert route not in state.julia_precompiled_routes
    registry = state.paths.quality_registry_path
    host = tmp_path / "bound-julia"
    with pytest.raises(ValueError, match="unknown Julia coverage precompile route: cuda"):
        coverage_julia_input._julia_precompile_launch(tmp_path, registry, host, "cuda", {})
    broken = tmp_path / "broken-quality-gates.json"
    broken.write_text(json.dumps({"components": []}), encoding="utf-8")
    with pytest.raises(CoverageArtifactError, match="julia quality component is absent"):
        coverage_julia_input._julia_precompile_launch(tmp_path, broken, host, "cpu", {})
    broken.write_text(
        json.dumps({"components": [{"component_id": "julia", "gates": {"build": []}}]}),
        encoding="utf-8",
    )
    with pytest.raises(CoverageArtifactError, match="rocm precompile command is missing"):
        coverage_julia_input._julia_precompile_launch(tmp_path, broken, host, "rocm", {})
    broken.write_text(
        json.dumps(
            {
                "components": [
                    {
                        "component_id": "julia",
                        "gates": {
                            "build": [["env", "python3", "src/julia/Kamerton/quality.jl", "build"]]
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CoverageArtifactError, match="does not invoke julia"):
        coverage_julia_input._julia_precompile_launch(tmp_path, broken, host, "rocm", {})


@pytest.mark.parametrize(
    "command_id",
    ("julia_cpu_blas_line_coverage", "julia_reactant_cpu_line_coverage"),
    ids=("openblas", "reactant-cpu"),
)
@pytest.mark.parametrize(
    "environment_id",
    ("unknown_child", "rust_coverage_child", "julia_reactant_llvm_bridge_child"),
    ids=("unknown", "other-language", "other-julia-environment"),
)
def test_should_refuse_unknown_environment_when_cpu_suites_name_another_child(
    command_id: str,
    environment_id: str,
) -> None:
    # Given: a registered CPU command assigned an unknown or foreign environment.
    command = {"id": command_id, "environment_id": environment_id}
    # When: ordinary command admission resolves the exact environment owner.
    # Then: no fallback to the native or generic closed child is possible.
    with pytest.raises(coverage_execution.UnimplementedEnvironmentError):
        coverage_execution.require_runner_environment(command)
    assert environment_id != JULIA_ENVIRONMENT_ID


@pytest.mark.parametrize(
    "missing",
    (
        pytest.param("julia_cpu_blas_line_coverage", id="openblas"),
        pytest.param("julia_reactant_cpu_line_coverage", id="reactant-cpu"),
        pytest.param("julia_reactant_line_coverage", id="reactant-rocm"),
    ),
)
def test_should_reject_missing_provider_suite_when_julia_is_registered(missing: str) -> None:
    # Given: the current declaration with exactly one required provider command removed.
    root = Path(__file__).resolve().parents[4]
    execution = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["execution"]
    execution["admitted_language_commands"] = [
        row for row in execution["admitted_language_commands"] if row["id"] != missing
    ]
    # When: the existing validator resolves the active Julia collection closure.
    # Then: no omitted host/device suite can become a successful coverage generation.
    with pytest.raises(CoverageArtifactError, match="command denominator differs"):
        admitted_commands(execution)


def test_should_reject_equal_count_substitution_when_cpu_suite_repeats_gpu_entry() -> None:
    # Given: all registered command IDs remain present but two launch the same suite.
    root = Path(__file__).resolve().parents[4]
    execution = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["execution"]
    rows = {row["id"]: row for row in execution["admitted_language_commands"]}
    rows["julia_reactant_cpu_line_coverage"]["argv"][-1] = rows["julia_reactant_line_coverage"][
        "argv"
    ][-1]
    # When: admission checks the command with the substituted entry.
    # Then: unchanged IDs and row count cannot substitute for the CPU tests.
    with pytest.raises(CoverageArtifactError, match="command differs: julia_reactant_cpu"):
        admitted_commands(execution)


@pytest.mark.parametrize("registry", ("quality", "coverage"), ids=("quality", "coverage"))
def test_should_fail_own_deprecations_when_registered_julia_commands_execute(
    registry: str,
) -> None:
    # Given: the ordinary command declarations, not an unregistered diagnostic command.
    root = Path(__file__).resolve().parents[4]
    path = "spec/quality-gates.json" if registry == "quality" else "spec/decisions/COV-001.json"
    document = json.loads((root / path).read_bytes())
    commands = (
        [
            argv
            for component in document["components"]
            for commands in component["gates"].values()
            for argv in commands
        ]
        if registry == "quality"
        else [row["argv"] for row in document["execution"]["admitted_language_commands"]]
    )
    # When: the registered command actually selects Julia.
    julia_commands = [argv for argv in commands if "julia" in argv]
    # Then: our deprecations fail without a global third-party warning suppression.
    assert julia_commands
    for argv in julia_commands:
        guarded = "src/julia/Kamerton/reactant_deprecation_guard.jl" in argv
        assert ("--depwarn=yes" if guarded else "--depwarn=error") in argv
        assert "--depwarn=no" not in argv
        assert not guarded or ("-L" in argv and "--compiled-modules=no" in argv)


def test_should_bind_only_shipping_inputs_when_collecting_julia_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the locks and launcher named by the real shipping project layout.
    root = Path(__file__).resolve().parents[4]
    layout = json.loads((root / "spec/julia-package-layout.json").read_bytes())
    paths = {
        relative
        for relative in layout["consumed_inputs"]["julia"]["paths"]
        if relative.endswith(".toml")
    } | {f"{coverage_julia.JULIA_ROOT}/bin/kamerton-engine-julia.in"}
    shipping_locks_and_launcher = 8
    assert len(paths) == shipping_locks_and_launcher
    for relative in {*paths, coverage_julia.JULIA_NONREPORTABLE_PATH}:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((root / relative).read_bytes())
    discarded = tmp_path / coverage_julia.JULIA_ROOT / "environments/unregistered/Manifest.toml"
    discarded.parent.mkdir()
    discarded.write_bytes(b"not a shipping lock")
    monkeypatch.setattr(coverage_julia_bridge, "input_fields", lambda *_: {})
    census = coverage_julia.JuliaCoverageCensus((), (), (), ())
    bridge_census = coverage_cpp.CppCoverageCensus((), (), (), ())
    # When: collect the inputs alongside an unrelated manifest.
    before = coverage_julia_input.input_fields(tmp_path, census, bridge_census)
    # Then: only shipping inputs affect identity, and a missing one is refused.
    rows = cast(tuple[dict[str, object], ...], before["julia_coverage_input_files"])
    assert {row["path"] for row in rows} == paths
    discarded.write_bytes(b"changed unrelated manifest still cannot affect coverage")
    assert coverage_julia_input.input_fields(tmp_path, census, bridge_census) == before
    active = tmp_path / coverage_julia.JULIA_ROOT / "environments/reactant/LocalPreferences.toml"
    active.write_bytes(active.read_bytes() + b"\n# mutate a shipping preference\n")
    assert coverage_julia_input.input_fields(tmp_path, census, bridge_census) != before
    active.unlink()
    with pytest.raises(coverage_julia.JuliaPathError, match=r"LocalPreferences\.toml"):
        coverage_julia_input.input_fields(tmp_path, census, bridge_census)
