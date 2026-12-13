"""Joined true/false command controls, never a real compiler or engine build receipt."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from benchmark_measurement_support import create_measurement_repository, reference
from benchmark_source_support import declare_synthetic_inputs
from benchmark_support import _git_executable, run_git
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_build import (
    build_configuration,
    registered_build,
    registered_build_commands,
    verify_build_responses,
)
from kamerton_benchmark.measurement.measurement_inputs import _verify_build_binding
from kamerton_benchmark.measurement.measurement_work import preflight_measurement
from kamerton_benchmark.models import BenchmarkCell, load_plan
from kamerton_benchmark.runtime import interpreted_runtime, runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime import capture_runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime_contract import interpreted_route_contract
from registered_runtimes.test_interpreted_runtime import runtime_control, successful_query


@pytest.fixture
def located_source_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind actual source queries to the fixture's existing closed-PATH Git locator."""
    executable = _git_executable()
    source_query = runtime_identity.source_identity

    def query(root: Path, *, engine_id: str, git_executable: Path | None = None) -> JsonObject:
        return source_query(root, engine_id=engine_id, git_executable=git_executable or executable)

    monkeypatch.setattr(runtime_identity, "source_identity", query)


@pytest.mark.parametrize(
    "command", [pytest.param("/bin/true", id="success"), pytest.param("/bin/false", id="failure")]
)
def test_should_join_registered_command_when_build_control_exits(
    tmp_path: Path, command: str
) -> None:
    # Given: a test-only registry row with a dependency-free command, not a compiler.
    fake = create_measurement_repository(tmp_path, kind="build")
    registry_path = fake.root / "spec/quality-gates.json"
    registry = load_json(registry_path, "test registry")
    component = next(
        require_object(value, "row")
        for value in require_array(registry["components"], "components")
        if require_object(value, "row")["component_id"] == "dotnet_educational"
    )
    require_object(component["gates"], "gates")["build"] = [[command]]
    registry_path.write_bytes(canonical_json_bytes(registry))
    plan = load_json(fake.plan, "test plan")
    environment = require_object(
        require_object(require_array(plan["cells"], "cells")[0], "cell")["route_binding"], "route"
    )["environment"]
    closed = {
        name: str(value) for name, value in require_object(environment, "environment").items()
    }
    logs = fake.root / "build/control-bundle/build-logs"
    # When: the existing isolated supervisor joins actual command execution.
    if command == "/bin/false":
        with pytest.raises(BenchmarkError, match="evidence retained"):
            registered_build(fake.root, "dotnet_educational", closed, logs, timeout_seconds=5)
    else:
        assert registered_build(
            fake.root, "dotnet_educational", closed, logs, timeout_seconds=5
        ) == [[command]]
    # Then: even failure retains terminal evidence, with no measurement clock.
    response = load_json(logs / "0000/worker-response.json", "joined response", canonical=True)
    assert response["duration_ns"] is None
    assert response["exit_code"] == (1 if command == "/bin/false" else 0)
    assert response["descendant_cleanup_status"] == "linux_subreaper_procfs_no_survivor_observed"


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["cmake", "-DCMAKE_BUILD_TYPE=Debug"], id="debug"),
        pytest.param(["cmake", "-DCMAKE_BUILD_TYPE=Release", "-fsanitize=address"], id="sanitizer"),
        pytest.param(
            ["cmake", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_CLANG_TIDY=clang-tidy"],
            id="clang-tidy",
        ),
        pytest.param(["cargo", "build"], id="unknown-optimization"),
        pytest.param(["echo", "julia", "-O2"], id="not-a-julia-invocation"),
        pytest.param(["julia", "--optimize=0", "build.jl", "-O2"], id="late-julia-marker"),
        pytest.param(["julia", "-O2", "-O0", "build.jl"], id="overridden-julia-optimization"),
        pytest.param(
            ["julia", "-O2", "-t", "1", "-O0", "build.jl"], id="override-after-option-value"
        ),
        pytest.param(["taskset", "-c", "0", "julia", "-O2", "build.jl"], id="unproven-launcher"),
        pytest.param(
            ["cmake", "-DCMAKE_BUILD_TYPE=Release", "-DKAMERTON_ENABLE_CXX_COVERAGE=ON"],
            id="enabled-coverage",
        ),
        pytest.param(
            ["cmake", "-DCMAKE_BUILD_TYPE=Release", "-DKAMERTON_ENABLE_CLANG_TIDY=ON"],
            id="enabled-tidy",
        ),
        pytest.param(
            ["cmake", "-DCMAKE_BUILD_TYPE=Release", "-DKAMERTON_ENABLE_CXX_COVERAGE=UNKNOWN"],
            id="unknown-coverage",
        ),
        pytest.param(
            ["make", "-f", "src/mojo/Makefile", "build-mojo-engine"],
            id="mojo-profile-not-explicit",
        ),
    ],
)
def test_should_refuse_timed_build_when_actual_configuration_is_not_optimized_clean(
    arguments: list[str],
) -> None:
    # Given: actual argv-shaped Debug/instrumented or optimization-unbound controls.
    # When: the same admission/replay attestation evaluates a timed route.
    with pytest.raises(BenchmarkError, match="optimized, non-instrumented"):
        build_configuration([list(arguments)], measured=True)
    # Then: untimed diagnostics do not invent an optimization requirement or a timed verdict.
    assert (
        build_configuration([list(arguments)], measured=False)["basis"]
        == "retained_actual_registry_build_argv"
    )


def test_should_admit_mojo_release_when_registered_build_names_optimized_shipping_profile() -> None:
    # Given: the actual Mojo row names the Release alias of its existing shipping recipe.
    root = Path(__file__).resolve().parents[4]
    commands = registered_build_commands(root, "mojo")
    expected = [
        "make",
        "-f",
        "src/mojo/Makefile",
        "Release",
    ]
    # When: the existing classifier admits that actual row without running a build.
    configuration = build_configuration(commands, measured=True)
    # Then: it records explicit optimization and no instrumented/debug configuration.
    assert commands == [expected]
    assert configuration["optimized"] is True
    assert configuration["instrumented_or_debug"] is False
    assert configuration["commands"] == commands
    assert configuration["basis"] == "retained_actual_registry_build_argv"


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["julia", "-O2", "build.jl"], id="julia-short-optimization"),
        pytest.param(
            ["fixture/bin/julia", "--optimize=2", "build.jl"], id="julia-long-optimization"
        ),
        pytest.param(
            ["cmake", "-DCMAKE_BUILD_TYPE=Release", "-DKAMERTON_ENABLE_CXX_COVERAGE=OFF"],
            id="disabled-coverage",
        ),
        pytest.param(
            ["cmake", "-DCMAKE_BUILD_TYPE=Release", "-DKAMERTON_ENABLE_CLANG_TIDY=OFF"],
            id="disabled-tidy",
        ),
    ],
)
def test_should_admit_actual_optimized_build_when_instrumentation_is_explicitly_disabled(
    arguments: list[str],
) -> None:
    # Given: explicit Julia optimization or an exact recognized disabled CMake option.
    # When: the same classifier used by admission and replay inspects actual argv.
    observed = build_configuration([list(arguments)], measured=True)
    # Then: OFF is not instrumentation; Julia optimization is not a fake Release marker.
    assert observed["optimized"] is True
    assert observed["instrumented_or_debug"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("canonical", id="noncanonical-profile"),
        pytest.param("path", id="retained-depth"),
        pytest.param("budget", id="impossible-bundle"),
        pytest.param("workload", id="bad-workload-digest"),
    ],
)
def test_should_refuse_inputs_before_build_when_admission_is_impossible(
    tmp_path: Path, mutation: str
) -> None:
    # Given: a valid explicit workload with one pre-build fault.
    fake = create_measurement_repository(tmp_path)
    plan = load_plan(fake.root, fake.plan)
    cell = plan.cells[0]
    if mutation == "canonical":
        profile = require_object(cell.training_profile, "profile")
        path = str(profile["path"])
        (fake.root / path).write_bytes((fake.root / path).read_bytes() + b"\n")
        cell = replace(cell, training_profile=reference(fake.root, path))
    elif mutation == "path":
        # Build outputs are identity-only, not retained payloads. Exercise the
        # actual capture closure so this remains a bundle-depth admission test.
        require_array(require_object(cell.route_binding, "route")["runtime_inputs"], "runtime")[
            0
        ] = {"path": "a/b/c/d/e/f/g/h/i", "byte_count": 1, "sha256": "a" * 64}
    elif mutation == "budget":
        require_object(
            require_object(plan.measurement_parameters, "parameters")["sampling"], "sampling"
        )["sample_count"] = 10000
    else:
        require_object(cell.training_profile, "profile")["sha256"] = "f" * 64
    # When: preflight runs directly, with no engine/compiler execution possible.
    with pytest.raises(BenchmarkError) as caught:
        preflight_measurement(fake.root, plan, cell)
    if mutation == "path":
        assert caught.value.code == "BENCH_ARTIFACT_DEPTH"
    # Then: failure happened before creation of any retained build log.
    assert not (fake.root / "build/control-bundle/build-logs").exists()


def test_should_refuse_missing_build_when_registered_interpreted_component_has_no_row(
    tmp_path: Path,
) -> None:
    # Given: an explicit registered component without a build gate.
    path = tmp_path / "spec"
    path.mkdir()
    (path / "quality-gates.json").write_bytes(
        canonical_json_bytes({"components": [{"component_id": "python_triton", "gates": {}}]})
    )
    # When: build admission examines the actual component, without a KeyError fallback.
    with pytest.raises(BenchmarkError) as failure:
        registered_build_commands(tmp_path, "python_triton")
    # Then: the unsupported route has a stable public refusal, never an invented build.
    assert failure.value.code == "BENCH_ENGINE_BUILD"


def test_should_refuse_invalid_gpu_binding_when_native_build_has_not_started(
    tmp_path: Path,
    located_source_git: None,
) -> None:
    del located_source_git
    # Given: a synthetic native CPU route improperly claiming a GPU sysfs path.
    fake = create_measurement_repository(tmp_path)
    cell = load_plan(fake.root, fake.plan).cells[0]
    require_object(cell.route_binding, "route")["gpu_device_path"] = "/outside-sysfs"
    logs = fake.root / "build/control-bundle/build-logs"
    # When: the actual device admission runs before any native build command.
    with pytest.raises(BenchmarkError) as failure:
        measurement_routes.prepare_measurement_route(fake.root, cell, logs, measured=True)
    # Then: the typed refusal cannot leave a build receipt or run the fake compiler.
    assert failure.value.code == "BENCH_FITNESS_DEVICE"
    assert not logs.exists()


def test_should_retain_injected_timeout_when_registered_command_does_not_complete(
    tmp_path: Path,
) -> None:
    # Given: a real sleep command, not a compiler, with an explicit one-second bound.
    fake = create_measurement_repository(tmp_path, kind="build")
    registry_path = fake.root / "spec/quality-gates.json"
    registry = load_json(registry_path, "fake registry")
    component = next(
        require_object(value, "component")
        for value in require_array(registry["components"], "components")
        if require_object(value, "component")["component_id"] == "dotnet_educational"
    )
    require_object(component["gates"], "gates")["build"] = [["/bin/sleep", "2"]]
    registry_path.write_bytes(canonical_json_bytes(registry))
    plan = load_json(fake.plan, "fake plan")
    declaration = require_object(
        require_object(require_array(plan["cells"], "cells")[0], "cell")["route_binding"], "route"
    )
    environment = {
        name: str(value)
        for name, value in require_object(declaration["environment"], "environment").items()
    }
    logs = fake.root / "build/timeout-control"
    # When: the existing isolated supervisor applies the caller's actual timeout.
    with pytest.raises(BenchmarkError, match="evidence retained"):
        registered_build(fake.root, "dotnet_educational", environment, logs, timeout_seconds=1)
    # Then: the failed join retains both the timeout input and terminal timed-out status, untimed.
    command = load_json(logs / "0000/command.json", "command")
    response = load_json(logs / "0000/worker-response.json", "response")
    assert command["timeout_seconds"] == 1 and response["status"] == "timed_out"
    assert response["duration_ns"] is None


def interpreted_repository(
    tmp_path: Path,
) -> tuple[Path, BenchmarkCell, JsonObject, list[JsonValue]]:
    """Prepare explicitly synthetic authority, never an interpreted engine receipt."""
    fake = create_measurement_repository(tmp_path)
    cell = load_plan(fake.root, fake.plan).cells[0]
    producer, packages = runtime_control(fake.root)
    engines_path = fake.root / "spec/engines.json"
    engines = load_json(engines_path, "synthetic engines")
    for value in require_array(engines["engines"], "engines"):
        engine = require_object(value, "engine")
        if engine["engine_id"] == cell.engine_id:
            engine["engine_id"] = "python_triton"
    engines_path.write_bytes(canonical_json_bytes(engines))
    registry_path = fake.root / "spec/quality-gates.json"
    registry = load_json(registry_path, "synthetic quality")
    registry["components"] = [
        value
        for value in require_array(registry["components"], "components")
        if require_object(value, "component")["component_id"] != "python_triton"
    ]
    for value in require_array(registry["components"], "components"):
        component = require_object(value, "component")
        if component["component_id"] == cell.engine_id:
            component["component_id"] = "python_triton"
            require_object(component["gates"], "gates").pop("build")
    registry_path.write_bytes(canonical_json_bytes(registry))
    execution = cell.requested_execution | {"engine_id": "python_triton"}
    layout: JsonObject = {
        "engines": [
            {
                "engine_id": "python_triton",
                **{
                    key: execution[key]
                    for key in ("backend_id", "provider_id", "target_id", "device_id")
                },
            }
        ]
    }
    (fake.root / "spec/python-package-layout.json").write_bytes(canonical_json_bytes(layout))
    declare_synthetic_inputs(
        fake.root, "python_triton", interpreted_route_contract("python_triton").lock_paths
    )
    for args in (("add", "."), ("commit", "--quiet", "-m", "synthetic interpreted authority")):
        run_git(fake.root, *args)
    source = runtime_identity.source_identity(
        fake.root, engine_id="python_triton", git_executable=_git_executable()
    )
    require_object(producer["source"], "source").update(
        commit=source["source_commit"], tree=source["source_tree"]
    )
    identity = capture_runtime_identity(fake.root, Path(sys.executable), producer, packages)
    (fake.root / "build/runtime-identity.json").write_bytes(canonical_json_bytes(identity))
    declaration = require_object(cell.route_binding, "route") | {
        "argv": [str(Path(sys.executable)), "-m", "kamerton_triton.runner"],
        "runtime_inputs": [reference(fake.root, "build/runtime-identity.json")],
        "build_outputs": [],
    }
    selected = replace(
        cell, engine_id="python_triton", requested_execution=execution, route_binding=declaration
    )
    return fake.root, selected, producer, packages


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("none", id="unchanged-runtime-tuple"),
        pytest.param("interpreter", id="changed-interpreter-digest"),
        pytest.param("package", id="changed-package-version"),
        pytest.param("tree", id="changed-source-tree"),
    ],
)
def test_should_bind_interpreted_route_when_actual_tuple_and_build_absence_join(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    located_source_git: None,
) -> None:
    del located_source_git
    # Given: a synthetic repository/route and supervised fact result; no Triton executes.
    root, selected, producer, packages = interpreted_repository(tmp_path)
    declaration = require_object(selected.route_binding, "route")
    actual = successful_query(producer, packages)
    if mutation == "interpreter":
        claimed = load_json(root / "build/runtime-identity.json", "tuple")
        require_object(claimed["executable"], "executable")["sha256"] = "0" * 64
        (root / "build/runtime-identity.json").write_bytes(canonical_json_bytes(claimed))
        declaration["runtime_inputs"] = [reference(root, "build/runtime-identity.json")]
    elif mutation == "package":
        require_object(packages[0], "package")["version"] = "2.0"
        actual = successful_query(producer, packages)
    elif mutation == "tree":
        claimed = load_json(root / "build/runtime-identity.json", "tuple")
        claimed["source_tree"] = "c" * 40
        (root / "build/runtime-identity.json").write_bytes(canonical_json_bytes(claimed))
        declaration["runtime_inputs"] = [reference(root, "build/runtime-identity.json")]
    monkeypatch.setattr(interpreted_runtime, "run_direct_child", lambda *_args: actual)
    # When: real binding joins the fixed query; mutations must refuse before ordinary work.
    logs = root / "build/interpreted-control/build-logs"
    if mutation != "none":
        with pytest.raises(BenchmarkError, match=r"tuple changed|source attestation differs"):
            measurement_routes.prepare_measurement_route(root, selected, logs, measured=True)
        return
    route = measurement_routes.prepare_measurement_route(root, selected, logs, measured=True)
    try:
        # Then: the real interpreter is bound, no build runs, and retained replay joins absence.
        assert route.binding["build_commands"] == [] and route.binding["build_outputs"] == []
        assert route.binding["prior_accepted_route_evidence_bound"] is False
        assert (
            require_object(route.binding["build_configuration"], "build")["kind"]
            == "interpreted_runtime"
        )
        retained = logs.parent / "route-inputs"
        for path in ("spec/quality-gates.json", "build/runtime-identity.json"):
            destination = retained / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((root / path).read_bytes())
        _verify_build_binding(
            logs.parent, route.binding, measured=True, timeout_seconds=selected.timeout_seconds
        )
        measurement_routes.reverify_measurement_route(
            root, route.binding, log_directory=root / "build/recheck-control"
        )
    finally:
        os.close(route.executable_fd)


def test_should_refuse_source_identity_when_git_is_absent_from_runtime_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: ordinary runtime source lookup with genuinely absent Git, not a test locator.
    monkeypatch.setenv("PATH", "")
    # When: the actual production source query cannot start.
    with pytest.raises(BenchmarkError) as failure:
        runtime_identity.source_identity(tmp_path, engine_id="dotnet_educational")
    # Then: missing tools retain the existing source refusal rather than an untyped crash.
    assert failure.value.code == "BENCH_ENGINE_SOURCE"
    assert failure.value.code == "BENCH_ENGINE_SOURCE"


def test_should_refuse_source_identity_when_located_git_observes_dirty_source(
    tmp_path: Path, located_source_git: None
) -> None:
    del located_source_git
    # Given: a real fixture repository with an uncommitted source addition.
    fake = create_measurement_repository(tmp_path)
    (fake.root / "src/dotnet/uncommitted.cs").write_text("// dirty source\n", encoding="utf-8")
    # When: the located real Git performs the unchanged cleanliness checks.
    with pytest.raises(BenchmarkError) as failure:
        runtime_identity.source_identity(fake.root, engine_id="dotnet_educational")
    # Then: closed-PATH location cannot substitute a fabricated clean source identity.
    assert failure.value.code == "BENCH_ENGINE_SOURCE"


def _assert_reactant_replay_refusals(
    bundle: Path,
    binding: JsonObject,
    command_path: Path,
    expected_rocm_depot: str,
) -> None:
    bound_environment = require_object(binding["environment"], "environment")
    poisoned_bound = {
        **binding,
        "environment": {**bound_environment, "JULIA_DEPOT_PATH": "/evil/rocm:/depot/immutable"},
    }
    for bad_binding in ({**binding, "engine_id": "python_jax"}, poisoned_bound):
        with pytest.raises(BenchmarkError) as refusal:
            verify_build_responses(bundle, bad_binding, 5)
        assert refusal.value.code == "BENCH_ENGINE_BUILD"
    command = load_json(command_path, "command", canonical=True)
    recorded_env = require_object(command["environment"], "env")
    original = command_path.read_bytes()
    try:
        for bad_key, bad_value in (
            ("JULIA_DEPOT_PATH", expected_rocm_depot),
            ("KAMERTON_JULIA_ROCM_DEPOT_PATH", "/evil/rocm:/depot/immutable"),
        ):
            mutated = dict(command)
            mutated["environment"] = {**recorded_env, bad_key: bad_value}
            command_path.write_bytes(canonical_json_bytes(mutated))
            with pytest.raises(BenchmarkError) as refusal:
                verify_build_responses(bundle, binding, 5)
            assert refusal.value.code == "BENCH_ENGINE_BUILD"
    finally:
        command_path.write_bytes(original)


def test_should_inject_rocm_depot_when_julia_registered_build_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a julia build row writing both depot vars and a ROCm-bound route environment.
    control = create_measurement_repository(tmp_path, kind="build")
    registry_path = control.root / "spec/quality-gates.json"
    registry = load_json(registry_path, "test registry")
    captured_depots = control.root / "captured-depots.txt"
    components = require_array(registry["components"], "components")
    script = (
        'printf "%s\\n%s" "$JULIA_DEPOT_PATH" "$KAMERTON_JULIA_ROCM_DEPOT_PATH"'
        f' > "{captured_depots}"'
    )
    components.append({"component_id": "julia", "gates": {"build": [["/bin/sh", "-c", script]]}})
    registry_path.write_bytes(canonical_json_bytes(registry))
    declaration = require_object(
        require_object(require_array(load_json(control.plan, "plan")["cells"], "cells")[0], "cell")[
            "route_binding"
        ],
        "route",
    )
    expected_cpu_depot = f"{control.root / 'build/julia/depot'}:/depot/immutable"
    expected_rocm_depot = f"{control.root / 'build/julia/depot-rocm'}:/depot/immutable"
    bound_environment = {
        name: str(value)
        for name, value in require_object(declaration["environment"], "environment").items()
    } | {"JULIA_DEPOT_PATH": expected_rocm_depot}
    caller_copy = dict(bound_environment)
    depot_calls: list[str] = []

    def resolve_depot(root: Path, *, reactant_route: str = "cpu") -> str:
        assert root == control.root
        depot_calls.append(reactant_route)
        return expected_cpu_depot if reactant_route == "cpu" else expected_rocm_depot

    shared_tools = __import__("kamerton_build.shared_tools", fromlist=["julia_depot_path"])
    monkeypatch.setattr(shared_tools, "julia_depot_path", resolve_depot)
    bundle = control.root / "build/reactant-control"
    # When: executing the registered build without caller-supplied KAMERTON_JULIA_ROCM_DEPOT_PATH.
    commands = registered_build(
        control.root, "julia", bound_environment, bundle / "build-logs", timeout_seconds=5
    )
    # Then: caller dict stays unchanged, JULIA_DEPOT_PATH resets to CPU, ROCm depot is injected.
    assert bound_environment == caller_copy and depot_calls == ["cpu", "rocm"]
    assert captured_depots.read_text(encoding="utf-8").splitlines() == [
        expected_cpu_depot,
        expected_rocm_depot,
    ]
    command_path = bundle / "build-logs/0000/command.json"
    command = load_json(command_path, "command", canonical=True)
    recorded_env = require_object(command["environment"], "env")
    assert recorded_env["JULIA_DEPOT_PATH"] == expected_cpu_depot
    assert recorded_env["KAMERTON_JULIA_ROCM_DEPOT_PATH"] == expected_rocm_depot
    binding: JsonObject = {
        "engine_id": "julia",
        "repository_root": str(control.root),
        "environment": cast(JsonObject, dict(bound_environment)),
        "build_commands": commands,
    }
    verify_build_responses(bundle, binding, 5)
    # Explicit override is preserved; mismatched engines or tampered depots refuse replay.
    explicit_env = {**bound_environment, "KAMERTON_JULIA_ROCM_DEPOT_PATH": "/custom/rocm"}
    registered_build(
        control.root,
        "julia",
        explicit_env,
        bundle / "explicit/build-logs",
        timeout_seconds=5,
    )
    assert depot_calls == ["cpu", "rocm"]
    assert captured_depots.read_text(encoding="utf-8").splitlines() == [
        expected_rocm_depot,
        "/custom/rocm",
    ]
    _assert_reactant_replay_refusals(bundle, binding, command_path, expected_rocm_depot)
