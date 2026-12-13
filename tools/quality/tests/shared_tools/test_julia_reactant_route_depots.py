"""Each Reactant route compiles into its own work depot; the shared package depot is one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_build import gpu_authority, shared_tools
from kamerton_quality.coverage_julia import coverage_julia_input

from tools.quality.tests.shared_tools.shared_tools_support import (
    install_fixture,
    julia_checkout,
    use_fixture_shared_root,
)

_QUALITY = "src/julia/Kamerton/quality.jl"


def _linked_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A checkout whose locator names a complete fixture shared depot."""
    root = tmp_path / "work"
    julia_checkout(root)
    use_fixture_shared_root(monkeypatch, root)
    install = shared_tools.Install("julia-depot", shared_tools.julia_lock_inputs(root), {})
    install_fixture(root, shared_tools.JULIA_SHARED_DEPOT, install, {"packages/.keep": b""})
    return root, install.folder()


def test_should_give_each_reactant_route_its_own_compile_depot_when_depots_are_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout with its shared package depot linked.
    root, shared = _linked_checkout(tmp_path, monkeypatch)
    # When: the CPU route's and the graphics-card route's depot paths are named.
    cpu = shared_tools.julia_depot_path(root)
    rocm = shared_tools.julia_depot_path(root, reactant_route="rocm")
    # Then: each has exactly one compile depot first, and both share the package depot.
    assert cpu == f"{root / shared_tools.JULIA_WORK_DEPOT}:{shared}"
    assert rocm == f"{root / shared_tools.JULIA_ROCM_WORK_DEPOT}:{shared}"
    assert (root / shared_tools.JULIA_ROCM_WORK_DEPOT).is_dir()


def test_should_refuse_an_unknown_reactant_route_when_a_depot_path_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout with its shared package depot linked.
    root, _shared = _linked_checkout(tmp_path, monkeypatch)
    # When: a route outside the two Reactant routes is asked for.
    with pytest.raises(shared_tools.SharedToolError, match="unknown Reactant route"):
        shared_tools.julia_depot_path(root, reactant_route="cuda")
    # Then: no depot for it was created.
    assert not (root / "build/julia/depot-cuda").exists()


@pytest.mark.parametrize(
    ("arguments", "names_rocm"),
    [
        pytest.param(("build",), True, id="reactant-build"),
        pytest.param(("build", "extra"), False, id="build-with-extra-argument"),
        pytest.param(("typecheck", "reactant_xla"), False, id="reactant-typecheck"),
        pytest.param(("typecheck", "all"), False, id="all-typecheck"),
        pytest.param(("format",), False, id="format"),
    ],
)
def test_should_name_the_graphics_card_depots_only_for_the_reactant_build_when_a_row_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: tuple[str, ...], names_rocm: bool
) -> None:
    # Given: a checkout with its shared package depot linked and one Julia gate row.
    root, _shared = _linked_checkout(tmp_path, monkeypatch)
    argv = ("julia", "--compiled-modules=existing", _QUALITY, *arguments)
    # When: the row's Julia inputs are formed.
    inputs = shared_tools.julia_row_inputs(root, argv)
    # Then: every row loads the CPU route's depots; only the Reactant build also names the
    # graphics-card route's depots, for its second precompile.
    assert inputs["JULIA_DEPOT_PATH"] == shared_tools.julia_depot_path(root)
    assert (shared_tools.JULIA_ROCM_DEPOT_SETTING in inputs) is names_rocm
    if names_rocm:
        assert inputs[shared_tools.JULIA_ROCM_DEPOT_SETTING] == shared_tools.julia_depot_path(
            root, reactant_route="rocm"
        )


@pytest.mark.parametrize(
    ("backend", "expected_route"),
    [
        pytest.param("cpu", "cpu", id="reactant-cpu-test"),
        pytest.param("rocm", "rocm", id="reactant-rocm-test"),
    ],
)
def test_should_select_the_matching_compile_depot_when_a_reactant_test_row_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, expected_route: str
) -> None:
    # Given: a checkout with its shared package depot linked and a Reactant test row.
    root, _shared = _linked_checkout(tmp_path, monkeypatch)
    argv = (
        "env",
        f"KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND={backend}",
        "julia",
        "--compiled-modules=existing",
        "src/julia/Kamerton/test/reactant/rocm_runtests.jl"
        if backend == "rocm"
        else "src/julia/Kamerton/test/reactant/runtests.jl",
    )
    # When: the test row's Julia inputs are formed.
    inputs = shared_tools.julia_row_inputs(root, argv)
    # Then: the row loads only the compile depot matching its Reactant route.
    assert inputs["JULIA_DEPOT_PATH"] == shared_tools.julia_depot_path(
        root, reactant_route=expected_route
    )
    assert shared_tools.JULIA_ROCM_DEPOT_SETTING not in inputs


@pytest.mark.parametrize(
    ("command_id", "route"),
    [
        pytest.param("julia_reactant_line_coverage", "rocm", id="gpu"),
        pytest.param("julia_reactant_cpu_line_coverage", "cpu", id="cpu"),
        pytest.param("julia_cpu_blas_line_coverage", "cpu", id="openblas"),
        pytest.param("julia_shared_line_coverage", "cpu", id="host"),
    ],
)
def test_should_select_the_compile_depot_by_route_when_a_coverage_command_launches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command_id: str, route: str
) -> None:
    # Given: the coverage child's environment, with the CPU route's resolved depots and the
    # backend the child selects; its REACTANT_* settings are stripped.
    root, _shared = _linked_checkout(tmp_path, monkeypatch)
    cpu = ":".join(
        Path(path).resolve(strict=True).as_posix()
        for path in shared_tools.julia_depot_path(root).split(":")
    )
    environment = {"JULIA_DEPOT_PATH": cpu, "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND": "rocm"}
    rule = Path(__file__).resolve().parents[4] / "spec/decisions/COV-001.json"
    commands = json.loads(rule.read_bytes())["execution"]["admitted_language_commands"]
    (argv,) = (tuple(command["argv"]) for command in commands if command["id"] == command_id)
    # When: the command's launch environment is chosen.
    chosen = coverage_julia_input._julia_route_environment(root, argv, environment)
    # Then: only the Reactant entry on the graphics-card route sees that route's depot.
    expected = shared_tools.julia_depot_path(root, reactant_route=route).split(":")
    assert chosen["JULIA_DEPOT_PATH"] == ":".join(
        Path(path).resolve(strict=True).as_posix() for path in expected
    )
    if command_id in {"julia_reactant_cpu_line_coverage", "julia_cpu_blas_line_coverage"}:
        assert chosen["KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND"] == "cpu"
        assert chosen["REACTANT_GPU"] == chosen["REACTANT_GPU_VERSION"] == "none"
        assert all(chosen.get(name) == "" for name in gpu_authority.HIDDEN_DEVICES)
    else:
        assert chosen["KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND"] == "rocm"
