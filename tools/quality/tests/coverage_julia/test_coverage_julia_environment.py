"""Closed Julia child environments and orchestration source authentication."""

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_build import shared_tools
from kamerton_quality import execution_resources, gate_registry
from kamerton_quality.coverage_cpp import coverage_cpp_environment
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import (
    coverage_environment,
    coverage_environment_hosts,
    coverage_execution,
    coverage_execution_commands,
    coverage_python_core,
)
from kamerton_quality.coverage_julia import coverage_julia_bridge, coverage_julia_input

_ORCHESTRATION_SOURCE = {
    "KAMERTON_SOURCE_COMMIT": "a" * 40,
    "KAMERTON_SOURCE_TREE": "b" * 40,
}


@pytest.mark.parametrize(
    "command_id",
    [
        pytest.param("python_coverage_run", id="canonical"),
        pytest.param("python_harness_coverage_run", id="harness"),
        pytest.param("python_quality_coverage_run", id="quality"),
        pytest.param("python_triton_coverage_run", id="triton"),
    ],
)
def test_should_scope_source_identity_when_python_and_native_julia_children_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command_id: str
) -> None:
    # Given: registered Python argv and a Julia overlay carrying whole-repository identity.
    root = Path(__file__).resolve().parents[4]
    decision = json.loads((root / "spec/decisions/COV-001.json").read_bytes())
    command = next(row for row in decision["execution"]["commands"] if row["id"] == command_id)
    overlay = {
        "PATH": "",
        "JULIA_DEPOT_PATH": str(tmp_path),
        **_ORCHESTRATION_SOURCE,
        "KAMERTON_SOURCE_BINDING_REFERENCE": "native-only",
    }
    state = coverage_execution._RunState(
        root,
        coverage_execution.default_coverage_paths(root),
        {},
        False,
        julia_host=tmp_path / "julia",
        julia_environment=overlay,
    )
    observed: list[Mapping[str, str]] = []

    def python_child(
        argv: tuple[str, ...], _root: Path, child: Mapping[str, str], log_stem: Path | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        assert log_stem is None  # no side-by-side collection is running here
        observed.append(child)
        marker = coverage_python_core.MARKER + json.dumps({"command_id": command_id}) + "\n"
        return subprocess.CompletedProcess(argv, 0, stderr=marker.encode())

    def native_child(_argv: tuple[str, ...], **kwargs: object) -> int:
        observed.append(cast(Mapping[str, str], kwargs["env"]))
        return 0

    monkeypatch.setattr(coverage_python_core, "run_child", python_child)
    monkeypatch.setattr(coverage_julia_input, "run_forwarded", native_child)
    monkeypatch.setattr(
        shared_tools,
        "julia_depot_path",
        lambda _root, *, reactant_route="cpu": {"cpu": str(tmp_path)}[reactant_route],
    )
    # The separate actual-compiler controls own Triton's cache/compiler projection.
    monkeypatch.setattr(coverage_environment, "python_triton_child", lambda _root, child: child)
    # When: the production dispatcher launches Python and then the native Julia command.
    argv = tuple(command["argv"])
    returned, status = coverage_execution_commands.launch_standard_command(state, command, argv)
    native = {"id": coverage_julia_input.JULIA_NATIVE_COMMAND_IDS[0]}
    coverage_execution_commands.launch_standard_command(state, native, ("julia", "--fixture"))
    # Then: only Python loses orchestration claims; precompile and native child retain them.
    assert (returned, status) == (argv, 0)
    python_precompile_and_native = 3
    assert len(observed) == python_precompile_and_native
    assert observed[0] == {"PATH": "", "JULIA_DEPOT_PATH": str(tmp_path)}
    assert observed[1]["REACTANT_GPU"] == "none"
    assert observed[1]["KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND"] == "cpu"
    assert all(observed[1][name] == value for name, value in _ORCHESTRATION_SOURCE.items())
    assert observed[2] == overlay == state.julia_environment
    assert all(observed[2][name] == value for name, value in _ORCHESTRATION_SOURCE.items())


@pytest.mark.parametrize(
    "component_id",
    (
        pytest.param("canonical_reference", id="canonical-reference"),
        pytest.param("python_triton", id="triton"),
    ),
)
def test_should_prepare_ordinary_python_tests_when_coverage_source_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component_id: str
) -> None:
    # Given: the actual registered ordinary command and an explicit Julia host/depot.
    repository = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(
        repository / "spec/quality-gates.json", repository
    )
    selected = next(row for row in components if row.component_id == component_id)
    command = selected.gates["test"][0 if component_id == "canonical_reference" else 1]
    host = tmp_path / "julia"
    host.write_bytes(b"authored host locator, never executed")
    host.chmod(0o700)
    depot = tmp_path / "depot"
    depot.mkdir()
    registry = tmp_path / "spec/engines.json"
    registry.parent.mkdir()
    registry.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(coverage_environment_hosts, "load_engine_ids", lambda *_a, **_k: ("julia",))
    monkeypatch.setattr(
        coverage_environment_hosts, "selected_test_executable", lambda *_a: str(host)
    )
    monkeypatch.setattr(
        coverage_observations, "_closed_test_environment", lambda *_a, **_k: {"PATH": ""}
    )
    # The independent compiler-confinement controls own Triton's C compiler setup.
    monkeypatch.setattr(coverage_environment, "python_triton_child", lambda _r, env, **_k: env)
    # Julia children read their depots through the shared-depot locator.
    monkeypatch.setattr(shared_tools, "julia_depot_path", lambda _root: str(depot))
    for name in _ORCHESTRATION_SOURCE:
        monkeypatch.delenv(name, raising=False)

    # When: the development executor prepares the real ordinary argv, without coverage.
    argv, child = coverage_observations.ordinary_test_command(tmp_path, command, coverage=False)

    # Then: Julia configuration survives, but no source identity is invented or inherited.
    assert argv[0] == ".venv/bin/python" and child["PATH"] == ""
    assert child["JULIA_DEPOT_PATH"] == depot.resolve().as_posix()
    assert child["JULIA_LOAD_PATH"] == "@:@stdlib"
    assert child["JULIA_PKG_OFFLINE"] == "true"
    assert not set(_ORCHESTRATION_SOURCE) & child.keys()
    with pytest.raises(coverage_environment_hosts.JuliaSourceBindingError):
        coverage_observations.ordinary_test_command(tmp_path, command, coverage=True)


def test_should_close_julia_overrides_when_native_coverage_uses_explicit_cached_depots(
    tmp_path: Path,
) -> None:
    # Given: one resolved host/depot and caller switches that cannot select another runtime route
    host = tmp_path / "bin/julia"
    host.parent.mkdir()
    host.write_bytes(b"host")
    host.chmod(0o700)
    depot = tmp_path / "depot"
    depot.mkdir()
    caller = {
        "PATH": str(host.parent),
        "JULIA_DEPOT_PATH": str(depot),
        "XLA_REACTANT_GPU_PREALLOCATE": "true",
        "XLA_REACTANT_GPU_MEM_FRACTION": "0.95",
        **_ORCHESTRATION_SOURCE,
    }
    # When: the existing child environment adds the Julia command-owned environment
    resolved, child = coverage_environment.julia_native_child(
        {
            "TZ": "UTC",
            "JULIA_PROJECT": "injected",
            "HSA_OVERRIDE_GFX_VERSION": "11.0.0",
            "KAMERTON_SOURCE_COMMIT": "c" * 40,
            "KAMERTON_OTHER_OVERRIDE": "injected",
            "XLA_REACTANT_GPU_PREALLOCATE": "true",
            "XLA_REACTANT_GPU_MEM_FRACTION": "0.95",
        },
        caller,
    )
    for command_id in coverage_julia_input.JULIA_NATIVE_COMMAND_IDS:
        coverage_execution.require_runner_environment(
            {"id": command_id, "environment_id": coverage_julia_input.JULIA_ENVIRONMENT_ID}
        )
    # Then: startup/load/depots and selected backend remain fixed without diagnostic overrides
    assert resolved == host.resolve()
    assert child["JULIA_DEPOT_PATH"] == depot.resolve().as_posix()
    assert child["JULIA_LOAD_PATH"] == "@:@stdlib"
    assert child["DISABLE_AMEND_COVERAGE_FROM_SRC"] == "no"
    assert child["KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND"] == "rocm"
    assert child["XLA_REACTANT_GPU_PREALLOCATE"] == "false"
    assert child["XLA_REACTANT_GPU_MEM_FRACTION"] == "0.25"
    assert "REACTANT_OPTIMIZER_TEST_BACKEND" not in child
    assert "JULIA_PROJECT" not in child and "HSA_OVERRIDE_GFX_VERSION" not in child
    assert child["TZ"] == "UTC"
    assert all(child[name] == value for name, value in _ORCHESTRATION_SOURCE.items())
    assert "KAMERTON_OTHER_OVERRIDE" not in child


@pytest.mark.parametrize(
    "command_id",
    (
        pytest.param("julia_reactant_bridge_coverage_configure", id="bridge-configure"),
        pytest.param("julia_reactant_bridge_coverage_build", id="bridge-build"),
        pytest.param("julia_reactant_bridge_profile_list", id="bridge-profiles"),
        pytest.param("julia_reactant_bridge_coverage_merge", id="bridge-merge"),
        pytest.param("julia_reactant_bridge_llvm_cov_json", id="bridge-export"),
        pytest.param("cpp_coverage_test", id="hip-control"),
        pytest.param("cpp_kokkos_coverage_test", id="kokkos-control"),
    ),
)
def test_should_disable_preallocation_only_when_the_reactant_bridge_child_launches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command_id: str
) -> None:
    # Given: the existing empty-base C++ environment and a hostile caller allocation switch.
    monkeypatch.setenv("XLA_REACTANT_GPU_PREALLOCATE", "true")
    monkeypatch.setenv("XLA_REACTANT_GPU_MEM_FRACTION", "0.95")
    base = {"LC_ALL": "C.UTF-8", "TMPDIR": str(tmp_path)}
    host = coverage_cpp_environment.CppToolHost(tmp_path, {}, tmp_path)
    state = coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        {},
        False,
        cpp_environment=coverage_cpp_environment.CppCoverageEnvironment(base, host),
    )
    observed: list[Mapping[str, str]] = []

    def capture(_argv: tuple[str, ...], **kwargs: object) -> int:
        observed.append(cast(Mapping[str, str], kwargs["env"]))
        return 0

    monkeypatch.setattr(coverage_cpp_environment, "require_cpp_process_argv", lambda argv, _: argv)
    monkeypatch.setattr(execution_resources, "run_forwarded", capture)
    bridge = command_id in coverage_julia_bridge.BRIDGE_COMMAND_IDS
    command: dict[str, object] = {
        "id": command_id,
        "environment_id": coverage_julia_bridge.BRIDGE_ENVIRONMENT_ID
        if bridge
        else coverage_cpp_environment.CPP_ENVIRONMENT_ID,
    }
    if command_id == coverage_julia_bridge.BRIDGE_COMMAND_IDS[-1]:
        command["stdout_path"] = coverage_julia_bridge.BRIDGE_RAW_PATH
    # When: every bridge command and a C++ control reach the existing launch seam.
    _, exit_status = coverage_execution_commands._launch_cpp_command(state, command, ("fixture",))
    # Then: only bridge children receive the explicit control; shared C++ state is unchanged.
    assert exit_status == 0
    expected_bridge = {
        **base,
        "XLA_REACTANT_GPU_PREALLOCATE": "false",
        "XLA_REACTANT_GPU_MEM_FRACTION": "0.25",
    }
    assert observed == [expected_bridge if bridge else base]
    assert "XLA_REACTANT_GPU_PREALLOCATE" not in base
    assert "XLA_REACTANT_GPU_MEM_FRACTION" not in base


@pytest.mark.parametrize(
    "source",
    (
        {},
        {"KAMERTON_SOURCE_COMMIT": "a" * 40},
        {"KAMERTON_SOURCE_TREE": "b" * 40},
        {**_ORCHESTRATION_SOURCE, "KAMERTON_SOURCE_COMMIT": ""},
        {**_ORCHESTRATION_SOURCE, "KAMERTON_SOURCE_COMMIT": "a" * 39},
        {**_ORCHESTRATION_SOURCE, "KAMERTON_SOURCE_TREE": "b" * 41},
        {**_ORCHESTRATION_SOURCE, "KAMERTON_SOURCE_COMMIT": "A" * 40},
        {**_ORCHESTRATION_SOURCE, "KAMERTON_SOURCE_TREE": "g" * 40},
        {**_ORCHESTRATION_SOURCE, "KAMERTON_SOURCE_TREE": "b" * 40 + "\n"},
    ),
    ids=(
        "both-missing",
        "tree-missing",
        "commit-missing",
        "empty",
        "short",
        "long",
        "uppercase",
        "nonhex",
        "trailing-newline",
    ),
)
def test_should_refuse_invalid_source_when_the_native_child_requires_orchestration(
    tmp_path: Path,
    source: dict[str, str],
) -> None:
    # Given: valid host/depot roots, but absent, partial or malformed orchestration identity.
    host = tmp_path / "julia"
    host.write_bytes(b"host")
    host.chmod(0o700)
    depot = tmp_path / "depot"
    depot.mkdir()
    runner = {"JULIA_DEPOT_PATH": str(depot), **source}
    # When: the existing native child projection authenticates the source pair.
    with pytest.raises(
        coverage_environment_hosts.JuliaSourceBindingError,
        match="COV001_JULIA_ORCHESTRATION_SOURCE_BINDING_INVALID",
    ):
        coverage_environment.julia_native_child(
            dict(_ORCHESTRATION_SOURCE),
            runner,
            host=host,
        )
    # Then: even a valid pair in the closed base cannot substitute for orchestration.
    assert source != _ORCHESTRATION_SOURCE


def test_should_forward_only_runner_answers_root_when_julia_child_is_activated(
    tmp_path: Path,
) -> None:
    # Given: a resolved Julia host, cached depot, canonical answers root, and spoofed closed root.
    host = tmp_path / "julia"
    host.write_bytes(b"host")
    host.chmod(0o700)
    depot = tmp_path / "depot"
    depot.mkdir()
    answers = (tmp_path / "answers").resolve()
    answers.mkdir()
    spoofed = (tmp_path / "spoofed").resolve()
    spoofed.mkdir()
    runner = {
        "JULIA_DEPOT_PATH": str(depot),
        "KAMERTON_ANSWERS_ROOT": answers.as_posix(),
        **_ORCHESTRATION_SOURCE,
    }
    # When: the Julia native child builds from a closed base carrying a spoofed answers path.
    _, child = coverage_environment.julia_native_child(
        {"TZ": "UTC", "KAMERTON_ANSWERS_ROOT": spoofed.as_posix()},
        runner,
        host=host,
    )
    _, without_runner_root = coverage_environment.julia_native_child(
        {"TZ": "UTC", "KAMERTON_ANSWERS_ROOT": spoofed.as_posix()},
        {"JULIA_DEPOT_PATH": str(depot), **_ORCHESTRATION_SOURCE},
        host=host,
    )
    # Then: only the validated runner root survives; a closed-base override is stripped.
    assert child["KAMERTON_ANSWERS_ROOT"] == answers.as_posix()
    assert "KAMERTON_ANSWERS_ROOT" not in without_runner_root
    with pytest.raises(coverage_environment.DotnetEnvironmentError, match="KAMERTON_ANSWERS_ROOT"):
        coverage_environment.julia_native_child(
            {"TZ": "UTC"},
            {**runner, "KAMERTON_ANSWERS_ROOT": "relative/answers"},
            host=host,
        )


def test_should_authenticate_clean_git_source_when_julia_test_child_lacks_exported_source_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a clean repository root with Julia registered and no exported KAMERTON_SOURCE_* vars.
    host = tmp_path / "julia"
    host.write_bytes(b"host")
    host.chmod(0o700)
    depot = tmp_path / "depot"
    depot.mkdir()
    (tmp_path / "spec").mkdir()
    (tmp_path / "spec/engines.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(coverage_environment_hosts, "load_engine_ids", lambda *_a, **_k: ("julia",))
    monkeypatch.setattr(
        coverage_environment_hosts,
        "selected_test_executable",
        lambda _root, name: str(host) if name == "julia" else "/usr/bin/git",
    )
    monkeypatch.setattr(shared_tools, "julia_depot_path", lambda _root: str(depot))
    for name in _ORCHESTRATION_SOURCE:
        monkeypatch.delenv(name, raising=False)
    dirty_state: list[tuple[str, ...]] = [()]
    monkeypatch.setattr(
        "kamerton_quality.coverage_evidence.coverage_raw_reuse.reuse_source_identity",
        lambda _root, _git: (
            [
                str(tmp_path),
                _ORCHESTRATION_SOURCE["KAMERTON_SOURCE_COMMIT"],
                _ORCHESTRATION_SOURCE["KAMERTON_SOURCE_TREE"],
            ],
            dirty_state[0],
        ),
    )
    # When: julia_test_child prepares a coverage comparison on a clean root vs a dirty root.
    child = coverage_environment_hosts.julia_test_child(tmp_path, {"PATH": ""}, coverage=True)
    dirty_state[0] = (" M tracked.py",)
    # Then: clean worktree identity is authenticated automatically; a dirty tree fails closed.
    assert child["KAMERTON_SOURCE_COMMIT"] == _ORCHESTRATION_SOURCE["KAMERTON_SOURCE_COMMIT"]
    assert child["KAMERTON_SOURCE_TREE"] == _ORCHESTRATION_SOURCE["KAMERTON_SOURCE_TREE"]
    with pytest.raises(coverage_environment_hosts.JuliaSourceBindingError):
        coverage_environment_hosts.julia_test_child(tmp_path, {"PATH": ""}, coverage=True)
