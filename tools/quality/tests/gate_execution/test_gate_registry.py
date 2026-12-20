"""Behavior tests for strict, literal-argv registry parsing."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_build import dotnet_stamp, shared_tools
from kamerton_build.registry import MANDATORY_SHARED_COMPONENT_KINDS
from kamerton_quality import bootstrap, gate_registry
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import (
    coverage_environment,
    coverage_environment_hosts,
    coverage_python_runtime,
)
from kamerton_quality.gate_registry import (
    QualityComponent,
    RegistryError,
    load_quality_components,
    run_registered_gates,
    timed_test_command,
)

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable


@pytest.mark.parametrize(
    ("registered", "declared", "admitted"),
    (
        (("julia",), ("julia",), True),
        (("future_engine",), ("future_engine",), True),
        (("future_engine",), (), False),
        ((), ("future_engine",), False),
    ),
    ids=("current-engine", "new-engine", "missing-component", "unregistered-component"),
)
def test_should_require_current_completeness_when_the_engine_roster_is_loaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registered: tuple[str, ...],
    declared: tuple[str, ...],
    admitted: bool,
) -> None:
    # Given: separately parsed declarations and the current engine registry.
    shared = (
        "benchmark_tui",
        "canonical_reference",
        "docs_site",
        "hardware_limits_native",
        "quality_tools",
        "smoke_harness",
    )
    components = tuple(
        QualityComponent(
            name,
            MANDATORY_SHARED_COMPONENT_KINDS.get(name, "compiled"),
            Path("src") / name,
            {},
            gate_registry.APPROVED_BUDGETS,
        )
        for name in sorted((*shared, *declared))
    )
    registry = tmp_path / "quality.json"
    registry.write_text('{"schema":"isolated-parser-fixture"}', encoding="utf-8")
    monkeypatch.setattr(gate_registry, "load_quality_components", lambda *_args: components)
    monkeypatch.setattr(gate_registry, "load_engine_ids", lambda _path: registered)
    # When: schema/completeness validation runs without a static byte pin or fixed stage list.
    # Then: current and future complete declarations pass, omissions and extras do not.
    if admitted:
        assert gate_registry.validate_quality_registry(registry, tmp_path) == components
    else:
        with pytest.raises(RegistryError, match="aggregate component or engine census differs"):
            gate_registry.validate_quality_registry(registry, tmp_path)


def _reuse_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Explicit draft-policy and fake-host fixture; never current build/reuse evidence."""
    # Runner discovery only; ordinary_test_command still constructs the closed child PATH.
    monkeypatch.setenv("PATH", str(fixture_executable("rm").parent))
    # This existing wiring fixture substitutes every command/host, not native Rust admission.
    # The actual-host fixture controls separately exercise the extended locator.
    prepare_tools = coverage_environment.stage_test_git_executable
    monkeypatch.setattr(
        coverage_environment,
        "stage_test_git_executable",
        lambda repository, runner, **_options: prepare_tools(repository, runner),
    )
    source = Path(__file__).resolve().parents[4]
    root = tmp_path / "repository"
    (root / "spec/decisions").mkdir(parents=True)
    decision = json.loads((source / "spec/decisions/COV-001.json").read_bytes())
    values = decision["execution"]["environment"]["allowlist"]["exact_values"]
    values.update(
        OPENBLAS_CORETYPE="Haswell",
        OPENBLAS_L2_SIZE="2048",
        OPENBLAS_NUM_THREADS="1",
        NPY_DISABLE_CPU_FEATURES="X86_V4",
    )
    values["PYTHONPATH"] = (
        "canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src"
    )
    _write_json(root / "spec/decisions/COV-001.json", decision)
    registry = json.loads((source / "spec/quality-gates.json").read_bytes())
    for component in registry["components"]:
        if component["component_id"] == "python_triton":
            command = component["gates"]["test"][1]
            assert "TRITON_CACHE_DIR=build/coverage/python_triton/triton-cache" in command
    _write_json(root / "spec/quality-gates.json", registry)
    (root / "spec/engines.json").write_bytes((source / "spec/engines.json").read_bytes())
    engines = json.loads((source / "spec/engines.json").read_bytes())
    for engine in engines["engines"]:
        for relative in set(engine["documentation"].values()):
            target = root / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((source / relative).read_bytes())
    (root / "global.json").write_bytes((source / "global.json").read_bytes())
    (root / "spec/rust-package-layout.json").write_bytes(
        (source / "spec/rust-package-layout.json").read_bytes()
    )
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"TEST ONLY fake selected interpreter")
    dotnet = root / "fake-dotnet"
    dotnet.write_bytes(b"TEST ONLY fake selected dotnet host")
    node = root / "fake-node"
    node.write_bytes(b"TEST ONLY fake selected node host")
    resolve_host = coverage_environment.resolve_executable_host
    fake_hosts = {"node": node}
    monkeypatch.setattr(
        coverage_environment,
        "resolve_executable_host",
        lambda name, environment: (
            resolve_host(name, environment) if name == "rm" else fake_hosts.get(name, dotnet)
        ),
    )
    monkeypatch.setattr(
        coverage_environment,
        "activate_dotnet_environment",
        lambda repository, execution, *_args: coverage_environment.DotnetEnvironment(
            coverage_environment.closed_test_environment(repository, execution),
            {},
            repository / "build/coverage/dotnet/home/.nuget/packages",
            coverage_environment.DotnetHost(dotnet, 1, "a" * 64),
        ),
    )
    _reuse_julia_host(root, monkeypatch)
    _reuse_sdk_runtimes(root, monkeypatch)
    compiler = root / "fake-clang"
    compiler.write_bytes(b"TEST ONLY fake selected C compiler")
    monkeypatch.setattr(coverage_environment_hosts, "triton_c_compiler", lambda _root: compiler)
    return root


def _reuse_julia_host(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the existing explicit host/depot pattern without executing Julia."""
    host = root / "fake-julia"
    host.write_bytes(b"TEST ONLY fake selected Julia host")
    host.chmod(0o700)
    depot = root / "depot"
    depot.mkdir()
    # Julia children read their depots through the shared-depot locator.
    # One fixture depot serves both Reactant routes; the build row also names the ROCm one.
    monkeypatch.setattr(shared_tools, "julia_depot_path", lambda _root, **_route: str(depot))
    # This fixture explicitly substitutes hosts/context; these are test-owned source claims.
    monkeypatch.setenv("KAMERTON_SOURCE_COMMIT", "a" * 40)
    monkeypatch.setenv("KAMERTON_SOURCE_TREE", "b" * 40)
    monkeypatch.setattr(
        coverage_environment_hosts, "selected_test_executable", lambda *_args: str(host)
    )


def _reuse_sdk_runtimes(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake JAX and IREE runtimes at their registered paths; nothing is installed or run."""
    for engine in ("python_jax", "python_iree"):
        python = root / f"build/quality/{engine}/runtime/bin/python"
        python.parent.mkdir(parents=True)
        python.write_bytes(f"TEST ONLY fake {engine} interpreter".encode())
    monkeypatch.setattr(
        bootstrap,
        "require_engine_runtime",
        lambda repository, engine: repository / f"build/quality/{engine}/runtime/bin/python",
    )


def _without_run_isolation(
    argv: tuple[str, ...], environment: Mapping[str, str]
) -> tuple[tuple[str, ...], Mapping[str, str]]:
    """A launched SDK or Triton test without its per-invocation empty scratch/cache directory."""
    normalized_env = dict(environment)
    triton_cache = normalized_env.get("TRITON_CACHE_DIR")
    if triton_cache is not None and Path(triton_cache).name.startswith("triton-cache-"):
        cache_path = Path(triton_cache)
        assert cache_path.is_dir() and not any(cache_path.iterdir())
        normalized_env["TRITON_CACHE_DIR"] = (cache_path.parent / "triton-cache").as_posix()
    if not argv or argv[0] not in coverage_python_runtime.RUNTIME_CHILDREN:
        return argv, normalized_env
    scratch = Path(normalized_env["HOME"]).parent
    assert argv[-2:] == (f"--basetemp={scratch / 'pytest'}", f"--junitxml={scratch / 'junit.xml'}")
    assert normalized_env["TMPDIR"] == str(scratch / "tmp")
    assert normalized_env["XDG_CACHE_HOME"] == normalized_env["HOME"]
    base = {
        name: value
        for name, value in normalized_env.items()
        if name not in {"HOME", "XDG_CACHE_HOME"}
    }
    return argv[:-2], {**base, "TMPDIR": str(scratch.parent)}


def _write_json(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def test_should_remove_only_fresh_cache_when_registered_cleanup_has_an_empty_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared_git_lookup: Path
) -> None:
    # Given: the exact registered cleanup, a stale synthetic cache and an empty child PATH
    selected_rm = fixture_executable("rm")
    monkeypatch.setenv("PATH", str(selected_rm.parent))
    relative = "build/coverage/python_triton/triton-cache"
    cache = tmp_path / relative
    cache.mkdir(parents=True)
    (cache / "stale").write_bytes(b"old synthetic cache")
    protected = cache.parent / "keep"
    protected.write_bytes(b"unrelated data")
    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    closed = {"PATH": str(empty_path)}
    monkeypatch.setattr(coverage_observations, "_closed_test_environment", lambda *_a, **_k: closed)
    # When: actual normal dispatch resolves the host and runs the bounded literal command
    argv, environment = coverage_observations.ordinary_test_command(
        tmp_path, ("rm", "-rf", "--", relative), coverage=False, prepare=True
    )
    result = subprocess.run(argv, cwd=tmp_path, env=environment, check=False, shell=False)
    # Then: only the intended cache is removed; no ambient PATH or shell is needed
    assert result.returncode == 0 and not cache.exists()
    assert protected.read_bytes() == b"unrelated data"
    assert Path(argv[0]).is_absolute() and Path(argv[0]) == selected_rm
    assert argv[1:] == ("-rf", "--", relative)
    assert environment == closed
    receipt = json.loads((tmp_path / "build/coverage/tmp/test-tools.json").read_bytes())
    assert receipt["git_executable"] == prepared_git_lookup.as_posix()


@pytest.mark.parametrize(
    "mutation",
    ("broad-target", "missing-separator", "changed-flags", "redirected-parent"),
    ids=("broad-target", "missing-separator", "changed-flags", "redirected-parent"),
)
def test_should_refuse_unsafe_target_when_closed_cache_cleanup_is_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    # Given: a changed cleanup command or a parent redirect to unrelated synthetic data
    root = tmp_path / "repo"
    root.mkdir()
    protected = tmp_path / "unrelated"
    protected.mkdir()
    marker = protected / "keep"
    marker.write_bytes(b"must remain")
    command: tuple[str, ...] = ("rm", "-rf", "--", "build/coverage/python_triton/triton-cache")
    if mutation == "broad-target":
        command = (*command[:-1], "build")
    elif mutation == "missing-separator":
        command = ("rm", "-rf", command[-1])
    elif mutation == "changed-flags":
        command = ("rm", "-r", "--", command[-1])
    else:
        parent = root / "build/coverage/python_triton"
        parent.parent.mkdir(parents=True)
        parent.symlink_to(protected, target_is_directory=True)
    monkeypatch.setattr(coverage_observations, "_closed_test_environment", lambda *_a, **_k: {})
    # When: normal dispatch validates the exact cleanup before resolving or launching rm
    # Then: neither a broader argv nor a symlink can redirect recursive deletion
    with pytest.raises(RegistryError, match=r"cache cleanup|repository root"):
        coverage_observations.ordinary_test_command(root, command, coverage=False)
    assert marker.read_bytes() == b"must remain"


def test_should_run_all_duplicates_with_closed_children_when_normal_execution_is_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: draft-aligned fake hosts/commands and full CI parent noise plus a stale private cache.
    root = _reuse_repository(tmp_path, monkeypatch)
    components = load_quality_components(root / "spec/quality-gates.json", root)
    # Ordinary CI builds retain the canonical receipt's artifact-affecting properties.
    for component in components:
        if component.component_id in {"dotnet_educational", "dotnet_optimized"}:
            for property_name in ("ContinuousIntegrationBuild", "Deterministic", "RunAnalyzers"):
                assert f"-p:{property_name}=true" in component.gates["build"][0]
    monkeypatch.setenv("GITHUB_RUN_ID", "TEST_ONLY_CI_LABEL")
    monkeypatch.setenv("DOTNET_EnableAVX512F", "0")
    cache = root / "build/coverage/python_triton/triton-cache"
    cache.mkdir(parents=True)
    stale = cache / "stale.bin"
    stale.write_bytes(b"TEST ONLY prior cache")
    executed: list[tuple[tuple[str, ...], Mapping[str, str]]] = []

    def fake_run(argv: tuple[str, ...], **kwargs: object) -> int:
        executed.append(_without_run_isolation(argv, cast(Mapping[str, str], kwargs["env"])))
        return 0

    def no_proof(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("standalone tests must not require coverage evidence")

    receipt = root / "build/coverage/tmp/test-tools.json"
    assert not receipt.exists()
    monkeypatch.setattr("kamerton_quality.gate_registry.run_forwarded", fake_run)
    # This executor fixture isolates source-building; native source custody has its own controls.
    monkeypatch.setattr(
        "kamerton_build.adapters.rust_source_build.bound_build_argv",
        lambda _root, _engine, argv, **_kwargs: argv,
    )
    expected = []
    for component in components:
        if component.component_id not in gate_registry._CLOSED_TEST_COMPONENTS:
            continue
        for command in component.gates["test"]:
            argv, environment = coverage_observations.ordinary_test_command(
                root, command, coverage=False
            )
            expected.append((timed_test_command(argv), environment))
    # When: normal quality execution runs the literal tests, with all subprocesses explicitly fake.
    passed = run_registered_gates(root, components, comparison_ref="fixture-base")
    # Then: every intended literal command executes with its closed semantics and multiplicity.
    assert passed and expected
    assert any("canonical-reference/tests" in argv for argv, _environment in expected)
    assert any("src/python/triton/tests" in argv for argv, _environment in expected)
    assert any("src/python/jax/tests" in argv for argv, _environment in expected)
    assert any("tools/quality/tests" in argv for argv, _environment in expected)
    dotnet = [argv for argv, _environment in expected if str(root / "fake-dotnet") in argv]
    assert dotnet and all(
        "test" in argv and "--no-build" in argv and "--no-restore" in argv for argv in dotnet
    )
    assert all(
        executed.count((argv, environment)) == expected.count((argv, environment))
        for argv, environment in expected
    )
    assert all(
        "GITHUB_RUN_ID" not in environment and "DOTNET_EnableAVX512F" not in environment
        for _argv, environment in expected
    )
    assert any("GITHUB_RUN_ID" in environment for _argv, environment in executed)
    assert not stale.exists()
    assert receipt.is_file()


@pytest.mark.parametrize(
    "configured",
    (pytest.param(True, id="external-answers"), pytest.param(False, id="checkout-answers")),
)
def test_should_forward_answers_root_into_every_closed_test_child_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    # Given: a complete closed-test fixture with or without an external canonical answers root.
    root = _reuse_repository(tmp_path, monkeypatch)
    components = load_quality_components(root / "spec/quality-gates.json", root)
    answers = (tmp_path / "external-answers").resolve()
    answers.mkdir()
    if configured:
        monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", answers.as_posix())
    else:
        monkeypatch.delenv("KAMERTON_ANSWERS_ROOT", raising=False)
    monkeypatch.setenv("GITHUB_RUN_ID", "TEST_ONLY_CI_LABEL")
    # When: every closed test component prepares its ordinary closed child environment.
    observed: dict[str, list[Mapping[str, str]]] = {}
    for component in components:
        if component.component_id not in gate_registry._CLOSED_TEST_COMPONENTS:
            continue
        observed[component.component_id] = [
            coverage_observations.ordinary_test_command(root, command, coverage=False)[1]
            for command in component.gates["test"]
        ]
    # Then: every closed child receives the canonical answers root iff configured, never CI noise.
    assert set(observed) == set(gate_registry._CLOSED_TEST_COMPONENTS)
    expected = answers.as_posix() if configured else None
    for environments in observed.values():
        assert environments
        for environment in environments:
            assert environment.get("KAMERTON_ANSWERS_ROOT") == expected
            assert "GITHUB_RUN_ID" not in environment


@pytest.mark.parametrize(
    "kind",
    (
        pytest.param("empty", id="empty"),
        pytest.param("relative", id="relative"),
        pytest.param("missing", id="missing"),
        pytest.param("symlink", id="symlink"),
        pytest.param("file", id="regular-file"),
        pytest.param("wrong-case", id="wrong-case"),
    ),
)
def test_should_refuse_invalid_answers_root_when_closed_child_environment_is_prepared(
    tmp_path: Path, kind: str
) -> None:
    # Given: the real closed policy and one malformed or non-canonical answers-root override.
    source = Path(__file__).resolve().parents[4]
    execution = cast(
        Mapping[str, object],
        json.loads((source / "spec/decisions/COV-001.json").read_bytes())["execution"],
    )
    target = (tmp_path / "real-answers").resolve()
    target.mkdir()
    link = tmp_path / "linked-answers"
    link.symlink_to(target, target_is_directory=True)
    regular_file = tmp_path / "answers-file"
    regular_file.write_bytes(b"not a directory")
    overrides: dict[str, dict[str, str]] = {
        "empty": {"KAMERTON_ANSWERS_ROOT": ""},
        "relative": {"KAMERTON_ANSWERS_ROOT": "relative/answers"},
        "missing": {"KAMERTON_ANSWERS_ROOT": (tmp_path / "absent").as_posix()},
        "symlink": {"KAMERTON_ANSWERS_ROOT": link.as_posix()},
        "file": {"KAMERTON_ANSWERS_ROOT": regular_file.as_posix()},
        "wrong-case": {"kamerton_answers_root": target.as_posix()},
    }
    # When: closed_test_environment validates the runner override.
    # Then: every malformed or symlinked override fails closed.
    with pytest.raises(coverage_environment.DotnetEnvironmentError, match="KAMERTON_ANSWERS_ROOT"):
        coverage_environment.closed_test_environment(
            tmp_path, execution, runner_environment=overrides[kind]
        )


@pytest.mark.parametrize("exit_code", [pytest.param(0, id="pass"), pytest.param(1, id="fail")])
def test_should_update_dotnet_build_stamp_when_registered_dotnet_build_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    # Given: a registered .NET build component and a fake gate command returning exit_code.
    component = QualityComponent(
        "dotnet_educational",
        "compiled",
        Path("src/dotnet"),
        {"build": (("dotnet", "build", "first.csproj"), ("dotnet", "build", "second.csproj"))},
        gate_registry.APPROVED_BUDGETS,
    )
    recorded: list[tuple[Path, str, str, int, int]] = []
    monkeypatch.setattr(gate_registry, "run_forwarded", lambda *_args, **_kwargs: exit_code)
    monkeypatch.setattr(
        dotnet_stamp,
        "after_row",
        lambda root, row, observed: recorded.append(
            (root, row.component.component_id, row.gate, row.index, observed)
        ),
    )
    # When: whole-repo gate execution runs the registered .NET build rows.
    passed = run_registered_gates(tmp_path, (component,))
    # Then: every .NET build row forwards its observed exit to dotnet_stamp.after_row.
    assert passed is (exit_code == 0)
    assert recorded == [
        (tmp_path, "dotnet_educational", "build", 0, exit_code),
        (tmp_path, "dotnet_educational", "build", 1, exit_code),
    ]
