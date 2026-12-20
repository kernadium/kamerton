"""Explicit standalone CPU-only recipes for mixed engines without ROCm."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from kamerton_build import execution, shared_tools
from kamerton_build.adapters import rust_native_inputs, rust_source_build, rust_source_recipes
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import bootstrap, resource_classification
from kamerton_quality.coverage_rust import coverage_rust_environment
from kamerton_smoke.source_inputs import SourceInputError

from tools.quality.tests.build_frontdoor.build_frontdoor_support import repository


def test_should_select_python_iree_test_splits_when_route_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the real registry where python_iree keeps its full ordinary test gate and declares
    # standalone_cpu_gates.test for --route cpu.
    registry = repository(tmp_path)
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: tmp_path)
    rows = registry.select(None, "python_iree")
    iree_row = rows[0]
    # When: test gates are selected for --route cpu vs --route gpu vs default (None).
    (cpu_comp,), _ = execution._selected_components(registry, rows, "test", "cpu")
    (gpu_comp,), _ = execution._selected_components(registry, rows, "test", "gpu")
    (full_comp,), _ = execution._selected_components(registry, rows, "test", None)
    # Then: default and gpu keep the ordinary gate; cpu selects -m "not rocm" without GPU token.
    assert full_comp.gates["test"] == tuple(tuple(cmd) for cmd in iree_row["gates"]["test"])
    assert gpu_comp.gates["test"] == full_comp.gates["test"]
    assert cpu_comp.gates["test"] == tuple(
        tuple(cmd) for cmd in iree_row["development"]["standalone_cpu_gates"]["test"]
    )
    assert "-m" in cpu_comp.gates["test"][0] and "not rocm" in cpu_comp.gates["test"][0]
    assert "gpu" not in resource_classification.gate_resources(
        "python_iree", "test", cpu_comp.gates["test"][0]
    )
    assert "gpu" in resource_classification.gate_resources(
        "python_iree", "test", gpu_comp.gates["test"][0]
    )


def _expected_command_route_gates(
    row: dict[str, object], route: str
) -> dict[str, tuple[tuple[str, ...], ...]]:
    gates = row["gates"]
    development = row["development"]
    assert isinstance(gates, dict) and isinstance(development, dict)
    routes = development["command_routes"]
    assert isinstance(routes, dict)
    selected: dict[str, tuple[tuple[str, ...], ...]] = {}
    for gate, commands in gates.items():
        kept = tuple(
            tuple(command)
            for command, command_route in zip(commands, routes[gate], strict=True)
            if command_route in {route, "both", "both_gpu_free"}
        )
        if kept:
            selected[gate] = kept
    return selected


def test_should_select_julia_standalone_cpu_recipe_when_route_cpu_is_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the real registry with julia's standalone_cpu_gates declared outside gates.build.
    registry = repository(tmp_path)
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: tmp_path)
    rows = registry.select(None, "julia")
    row = rows[0]
    # When: complete check gates are selected for default (None), --route gpu, and --route cpu.
    (full_check,), _ = execution._selected_components(registry, rows, "check", None)
    (gpu_check,), _ = execution._selected_components(registry, rows, "check", "gpu")
    (cpu_check,), _ = execution._selected_components(registry, rows, "check", "cpu")
    # Then: default matches every registered command in order (including HIP bridge + ROCm tests);
    # --route gpu matches command_routes exactly in order; --route cpu combines standalone overrides
    # with inherited CPU-routed gates (duplication, typecheck) in exact order.
    expected_full = {
        gate: tuple(tuple(command) for command in commands)
        for gate, commands in row["gates"].items()
    }
    expected_gpu = _expected_command_route_gates(row, "gpu")
    expected_cpu = {
        **_expected_command_route_gates(row, "cpu"),
        **{
            gate: tuple(tuple(command) for command in commands)
            for gate, commands in row["development"]["standalone_cpu_gates"].items()
        },
    }
    assert full_check.gates == expected_full
    assert gpu_check.gates == expected_gpu
    assert cpu_check.gates == expected_cpu
    assert any(
        cmd[-1] == "src/julia/Kamerton/test/reactant_host_runtests.jl"
        for cmd in full_check.gates["test"]
    )
    assert any(
        cmd[-2:] == ("src/julia/Kamerton/test/reactant_host_runtests.jl", "--cpu-only")
        for cmd in cpu_check.gates["test"]
    )
    assert cpu_check.gates["duplication"] == expected_full["duplication"]
    assert cpu_check.gates["typecheck"] == expected_full["typecheck"]
    # And shared_tools.julia_row_inputs omits KAMERTON_JULIA_ROCM_DEPOT_PATH for build-cpu.
    monkeypatch.setattr(
        shared_tools,
        "julia_depot_path",
        lambda _root, *, reactant_route="cpu": f"/fixture/{reactant_route}-depot",
    )
    cpu_inputs = shared_tools.julia_row_inputs(tmp_path, cpu_check.gates["build"][0])
    full_inputs = shared_tools.julia_row_inputs(tmp_path, full_check.gates["build"][2])
    assert "KAMERTON_JULIA_ROCM_DEPOT_PATH" not in cpu_inputs
    assert "KAMERTON_JULIA_ROCM_DEPOT_PATH" in full_inputs


def test_should_select_mojo_and_rust_burn_routes_in_order_when_route_cpu_is_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the real registry with mojo and rust_burn standalone_cpu_gates.
    registry = repository(tmp_path)
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: tmp_path)
    mojo_rows = registry.select(None, "mojo")
    mojo_row = mojo_rows[0]
    # When: _selected_components resolves full, gpu, and cpu routes for mojo and rust_burn.
    (mojo_full,), _ = execution._selected_components(registry, mojo_rows, "check", None)
    (mojo_gpu,), _ = execution._selected_components(registry, mojo_rows, "check", "gpu")
    (mojo_cpu,), _ = execution._selected_components(registry, mojo_rows, "check", "cpu")
    expected_mojo_full = {
        gate: tuple(tuple(command) for command in commands)
        for gate, commands in mojo_row["gates"].items()
    }
    expected_mojo_cpu = {
        **_expected_command_route_gates(mojo_row, "cpu"),
        **{
            gate: tuple(tuple(command) for command in commands)
            for gate, commands in mojo_row["development"]["standalone_cpu_gates"].items()
        },
    }
    burn_rows = registry.select(None, "rust_burn")
    burn_row = burn_rows[0]
    (burn_full,), _ = execution._selected_components(registry, burn_rows, "check", None)
    (burn_cpu,), _ = execution._selected_components(registry, burn_rows, "check", "cpu")
    # Then: full/gpu keep ordinary gates while cpu selects the standalone CPU recipes.
    assert mojo_full.gates == expected_mojo_full
    assert mojo_gpu.gates == _expected_command_route_gates(mojo_row, "gpu")
    assert mojo_cpu.gates == expected_mojo_cpu
    assert mojo_cpu.gates["duplication"] == expected_mojo_full["duplication"]
    assert mojo_cpu.gates["lint"] == (("make", "-f", "src/mojo/Makefile", "lint-mojo-native-cpu"),)
    assert burn_full.gates == {
        gate: tuple(tuple(command) for command in commands)
        for gate, commands in burn_row["gates"].items()
    }
    assert burn_cpu.gates == {
        gate: tuple(tuple(command) for command in commands)
        for gate, commands in burn_row["development"]["standalone_cpu_gates"].items()
    }


def test_should_bind_rust_burn_standalone_cpu_recipe_when_unregistered_is_refused(
    tmp_path: Path,
) -> None:
    # Given: the real registry and layout with rust_burn standalone_cpu_gates.
    registry = repository(tmp_path)
    burn_row = registry.select(None, "rust_burn")[0]
    standalone_build = list(burn_row["development"]["standalone_cpu_gates"]["build"][0])
    standalone_all_targets = list(burn_row["development"]["standalone_cpu_gates"]["test"][1])
    standalone_lib = list(burn_row["development"]["standalone_cpu_gates"]["test"][0])
    mixed_build = list(burn_row["gates"]["build"][0])
    # When: bound_build_argv inspects mixed build, standalone build, standalone tests, and a fake.
    bound_mixed = rust_source_build.bound_build_argv(tmp_path, "rust_burn", mixed_build)
    bound_standalone = rust_source_build.bound_build_argv(tmp_path, "rust_burn", standalone_build)
    bound_test = rust_source_build.bound_build_argv(
        tmp_path, "rust_burn", standalone_all_targets, gate="test"
    )
    passthrough_lib = rust_source_build.bound_build_argv(
        tmp_path, "rust_burn", standalone_lib, gate="test"
    )
    # Then: standalone build/integration tests carry --standalone-cpu; mixed build stays unchanged;
    # --lib without --all-targets/--bins/--tests passes through; fabricated commands are refused.
    assert "--standalone-cpu" not in bound_mixed
    assert bound_standalone[-1] == "--standalone-cpu"
    assert bound_test[-1] == "--standalone-cpu"
    assert passthrough_lib == standalone_lib
    recipe = rust_source_recipes.load_recipe(tmp_path, "rust_burn", "build", 0, standalone_cpu=True)
    assert recipe.standalone_cpu is True
    assert recipe.command == standalone_build
    tampered = [*standalone_build, "--bins"]
    with pytest.raises(SourceInputError, match="exact registered Cargo recipe"):
        rust_source_build.bound_build_argv(tmp_path, "rust_burn", tampered)


def test_should_skip_rocm_and_llvm_when_rust_burn_standalone_cpu_is_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a checkout with rust_burn/rust_cubecl registered, a valid .venv python, and no ROCm.
    monkeypatch.setattr(
        rust_native_inputs,
        "registered_engines",
        lambda _root, **_kwargs: frozenset({"rust_burn", "rust_cubecl"}),
    )
    venv_python = tmp_path / ".venv/bin/python"
    venv_python.parent.mkdir(parents=True, exist_ok=True)
    venv_python.symlink_to(Path(sys.executable).resolve(strict=True))
    no_rocm_env = {"PATH": "", "ROCM_PATH": str(tmp_path / "absent-rocm")}
    # When: registered_native_inputs runs for rust_burn standalone CPU vs mixed vs fixed-image.
    standalone_inputs = rust_native_inputs.registered_native_inputs(
        tmp_path,
        no_rocm_env,
        selected_engines=frozenset({"rust_burn"}),
        standalone_cpu_engines=frozenset({"rust_burn"}),
    )
    # Then: standalone CPU succeeds without ROCm/LLVM while retaining Burn Python inputs;
    # mixed rust_burn, rust_cubecl, and fixed-image coverage all refuse.
    assert "ROCM_PATH" not in standalone_inputs
    assert "XDG_DATA_HOME" not in standalone_inputs
    assert standalone_inputs["KAMERTON_CANONICAL_PYTHON"] == venv_python.as_posix()
    with pytest.raises(ValueError, match="ROCM_PATH"):
        rust_native_inputs.registered_native_inputs(
            tmp_path, no_rocm_env, selected_engines=frozenset({"rust_burn"})
        )
    with pytest.raises(ValueError, match="only declared for rust_burn"):
        rust_native_inputs.registered_native_inputs(
            tmp_path,
            no_rocm_env,
            selected_engines=frozenset({"rust_cubecl"}),
            standalone_cpu_engines=frozenset({"rust_cubecl"}),
        )
    with pytest.raises(ValueError, match="fixed-image"):
        rust_native_inputs.registered_native_inputs(
            tmp_path,
            no_rocm_env,
            selected_engines=frozenset({"rust_burn"}),
            standalone_cpu_engines=frozenset({"rust_burn"}),
            policy=rust_native_inputs.NativeInputPolicy(fixed_image=True),
        )


def test_should_isolate_standalone_cpu_rust_path_when_mixed_with_full_and_narrow_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a checkout with rust_educational and rust_burn, fake rustup/native/ROCm tools,
    # and all three operations (full staging -> standalone setup -> narrow coverage) in one folder.
    repo = tmp_path / "repo"
    repo.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("rustup", "cc", "ld", "c++", "ar", "as"):
        tool = bin_dir / name
        tool.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        tool.chmod(0o755)
    (bin_dir / "cargo").symlink_to(bin_dir / "rustup")
    (bin_dir / "rustc").symlink_to(bin_dir / "rustup")
    rocm = tmp_path / "rocm"
    hipconfig = rocm / "bin/hipconfig"
    hipconfig.parent.mkdir(parents=True)
    hipconfig.write_text("#!/bin/sh\necho /rocm\n", encoding="utf-8")
    hipconfig.chmod(0o755)
    cargo_home = tmp_path / "cargo"
    rustup_home = tmp_path / "rustup"
    cargo_home.mkdir()
    rustup_home.mkdir()
    monkeypatch.setattr(
        coverage_rust_environment,
        "_registered_engines",
        lambda _root: frozenset({"rust_educational", "rust_burn"}),
    )
    monkeypatch.setattr(coverage_rust_environment, "_rocm_root", lambda _env: rocm)
    monkeypatch.setattr(coverage_rust_environment, "load_parts_annex", lambda _root: None)
    monkeypatch.setattr(
        coverage_rust_environment, "source_environment", lambda _root, _env: {"SOURCE": "ok"}
    )
    monkeypatch.setattr(
        coverage_rust_environment, "registered_native_inputs", lambda *_args, **_kwargs: {}
    )
    full_env = {
        "PATH": bin_dir.as_posix(),
        "CARGO_HOME": cargo_home.as_posix(),
        "RUSTUP_HOME": rustup_home.as_posix(),
    }
    no_rocm_env = {**full_env, "ROCM_PATH": str(tmp_path / "absent-rocm")}
    # When: full coverage activates first, then standalone setup, then narrow educational coverage.
    full = coverage_rust_environment.activate_rust_environment(
        repo, full_env, cargo_home, rustup_home
    )
    standalone = coverage_rust_environment.activate_standalone_cpu_rust_environment(
        repo, no_rocm_env, cargo_home, rustup_home
    )
    narrow = coverage_rust_environment.activate_rust_environment(
        repo,
        full_env,
        cargo_home,
        rustup_home,
        selected_engines=frozenset({"rust_educational"}),
    )
    # Then: standalone uses its own protected folder without ROCm; full and narrow share
    # build/coverage/rust/path with zero collision and keep v0.1.0 RUSTFLAGS on narrow coverage.
    assert full.host.hipconfig == hipconfig
    assert standalone.host.hipconfig is None
    assert standalone.host.ld_entry.parent != full.host.ld_entry.parent
    assert narrow.host.ld_entry.parent == full.host.ld_entry.parent
    assert narrow.host.hipconfig == hipconfig
    assert narrow.child["RUSTFLAGS"] == "-Z unstable-options -C linker-features=+lld"
    assert "RUSTFLAGS" not in standalone.child


@pytest.mark.parametrize(
    ("component_id", "mutation", "expected_message"),
    [
        pytest.param(
            "rust_educational",
            "cpu-row",
            "only a mixed row declares standalone CPU gates",
            id="cpu-row-forbids-standalone",
        ),
        pytest.param(
            "rust_burn",
            "explicit-null",
            "standalone_cpu_gates must be a nonempty subset of registered gates",
            id="explicit-null-refused",
        ),
        pytest.param(
            "rust_burn",
            "missing-gate-without-split",
            "standalone_cpu_gates without command_routes must name every registered gate",
            id="unsplit-missing-gate-refused",
        ),
    ],
)
def test_should_refuse_malformed_standalone_cpu_gates_when_loading_registry(
    tmp_path: Path,
    component_id: str,
    mutation: str,
    expected_message: str,
) -> None:
    # Given: a registry with one planted standalone_cpu_gates defect.
    repository(tmp_path)
    path = tmp_path / "spec/quality-gates.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    row = next(item for item in document["components"] if item["component_id"] == component_id)
    if mutation == "cpu-row":
        row["development"]["standalone_cpu_gates"] = {"build": [["cargo", "build"]]}
    elif mutation == "explicit-null":
        row["development"]["standalone_cpu_gates"] = None
    else:
        del row["development"]["standalone_cpu_gates"]["lint"]
    path.write_text(json.dumps(document), encoding="utf-8")
    # When: Registry.load validates the component.
    # Then: the malformed standalone_cpu_gates declaration is rejected by name.
    with pytest.raises(BuildError, match=expected_message):
        Registry.load(tmp_path)
