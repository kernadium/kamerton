"""A mixed row's declared CPU and GPU commands together are exactly its registered commands.

Hosted CPU runners call `check --family F --route cpu`. A mixed row offers that route only when
it names a route for every registered command; the CPU part and the GPU part then partition the
commands, and a pytest command split by marker is the old command with complementary selections.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from kamerton_build import execution, gpu_routing
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import bootstrap

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository


def _split_rows(registry: Registry) -> list[dict[str, Any]]:
    return [row for row in registry.select(None, None) if "command_routes" in row["development"]]


def _registry_with_marker_split(path: Path) -> Registry:
    """The actual registry, with python_iree's test split by its rocm marker into a CPU command
    and a GPU command, the shape hosted CPU runners need."""
    repository(path)
    registry_file = path / "spec/quality-gates.json"
    document = json.loads(registry_file.read_text())
    row = next(item for item in document["components"] if item["component_id"] == "python_iree")
    (command,) = row["gates"]["test"]
    target = command.index("src/python/iree/tests")
    row["gates"]["test"] = [
        [*command[:target], "-m", "not rocm", *command[target:]],
        [*command[:target], "-m", "rocm", *command[target:]],
    ]
    row["development"].pop("standalone_cpu_gates", None)
    row["development"]["command_routes"] = {
        gate: ["cpu", "gpu"] if gate == "test" else ["cpu"] * len(commands)
        for gate, commands in row["gates"].items()
    }
    registry_file.write_text(json.dumps(document))
    return Registry.load(path)


def _registry_with_unsplit_mixed(path: Path) -> Registry:
    """A synthetic mixed row lacking both command_routes and standalone_cpu_gates."""
    repository(path)
    registry_file = path / "spec/quality-gates.json"
    document = json.loads(registry_file.read_text())
    row = next(item for item in document["components"] if item["component_id"] == "rust_burn")
    row["development"].pop("standalone_cpu_gates", None)
    row["development"].pop("command_routes", None)
    registry_file.write_text(json.dumps(document))
    return Registry.load(path)


def _registry_with_built_split(path: Path) -> Registry:
    """The actual registry, with rust_burn split so that its build serves both routes, its first
    test runs on the CPU and the rest on the GPU."""
    repository(path)
    registry_file = path / "spec/quality-gates.json"
    document = json.loads(registry_file.read_text())
    row = next(item for item in document["components"] if item["component_id"] == "rust_burn")
    row["development"].pop("standalone_cpu_gates", None)
    row["development"]["command_routes"] = {
        gate: (
            ["both"] * len(commands)
            if gate == "build"
            else ["cpu"] + ["gpu"] * (len(commands) - 1)
            if gate == "test"
            else ["cpu"] * len(commands)
        )
        for gate, commands in row["gates"].items()
    }
    registry_file.write_text(json.dumps(document))
    return Registry.load(path)


def _registries(path: Path) -> list[Registry]:
    """The actual registry (its split rows, if any) and the two planted splits."""
    return [
        Registry.load(ROOT),
        _registry_with_marker_split(path / "marker"),
        _registry_with_built_split(path / "built"),
    ]


# The only variables, besides the pytest -m selection, in which a CPU command and a GPU command of
# one split may differ. They choose the devices a process sees: host commands unset the visibility
# variables, and JAX's device tests need JAX_PLATFORMS=rocm with the GPU visible.
DEVICE_SELECTION_VARIABLES = frozenset(
    {
        "JAX_PLATFORMS",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    }
)
# The only interpreters a split may exchange: Triton's GPU tests need the component's own runtime
# (a ROCm Torch with Triton), while its CPU tests run on the family's quality interpreter.
INTERCHANGEABLE_INTERPRETERS = frozenset(
    {".venv/bin/python", "build/quality/python_triton/runtime/bin/python"}
)


def _marker(command: list[str]) -> tuple[list[str], str | None]:
    """The command without its pytest -m selection and its device-selection variables (set with
    NAME=value or unset with -u NAME), with an interchangeable interpreter named alike, and that
    selection."""
    base: list[str] = []
    arguments = iter(command)
    for argument in arguments:
        if argument == "-u" and base[:1] == ["env"]:
            name = next(arguments)
            if name not in DEVICE_SELECTION_VARIABLES:
                base += [argument, name]
        elif argument in INTERCHANGEABLE_INTERPRETERS:
            base.append("python")
        elif argument.partition("=")[0] not in DEVICE_SELECTION_VARIABLES or "=" not in argument:
            base.append(argument)
    if "pytest" not in base or "-m" not in base[base.index("pytest") :]:
        return base, None
    position = base.index("-m", base.index("pytest"))
    return base[:position] + base[position + 2 :], base[position + 1]


_CPU_XDIST_WORKERS = ("-p", "xdist", "-n", "8", "--dist", "loadscope")


def _without_cpu_xdist(arguments: list[str]) -> list[str]:
    width = len(_CPU_XDIST_WORKERS)
    for index in range(len(arguments) - width + 1):
        if tuple(arguments[index : index + width]) == _CPU_XDIST_WORKERS:
            return [*arguments[:index], *arguments[index + width :]]
    return arguments


def _complement(cpu: list[str], gpu: list[str]) -> bool:
    """Whether a CPU and a GPU pytest command differ only in complementary selections, device
    variables, and CPU-only xdist worker flags, so together they collect the full suite."""
    (cpu_base, cpu_selection), (gpu_base, gpu_selection) = _marker(cpu), _marker(gpu)
    return (
        _without_cpu_xdist(cpu_base) == gpu_base
        and cpu_selection is not None
        and gpu_selection is not None
        and (cpu_selection == f"not {gpu_selection}" or gpu_selection == f"not {cpu_selection}")
    )


def test_should_partition_every_registered_command_when_a_mixed_row_declares_routes(
    tmp_path: Path,
) -> None:
    # Given: every split mixed row, in the actual registry and in the planted marker split.
    rows = [row for registry in _registries(tmp_path) for row in _split_rows(registry)]
    assert rows
    for row in rows:
        # Compare the ordinary command_routes partition without standalone_cpu_gates overrides.
        development = {
            key: value for key, value in row["development"].items() if key != "standalone_cpu_gates"
        }
        # When: each route's commands are selected.
        cpu = gpu_routing.routed_gates(row["gates"], development, "cpu")
        gpu = gpu_routing.routed_gates(row["gates"], development, "gpu")
        # Then: per gate, walking the declaration in registry order takes each command from the
        # route that runs it (both shared marks from both), rebuilding the registered commands.
        for gate, commands in row["gates"].items():
            declared = development["command_routes"][gate]
            parts = {"cpu": iter(cpu.get(gate, ())), "gpu": iter(gpu.get(gate, ()))}
            rebuilt = []
            for route in declared:
                taken = [
                    tuple(next(parts[name]))
                    for name in ("cpu", "gpu")
                    if route in {name, "both", "both_gpu_free"}
                ]
                assert len(set(taken)) == 1, (row["component_id"], gate)
                rebuilt.append(taken[0])
            registered = [tuple(command) for command in commands]
            assert [tuple(command) for command in rebuilt] == registered, row["component_id"]
            assert all(next(part, None) is None for part in parts.values())


def test_should_select_complementary_markers_when_a_pytest_command_is_split(
    tmp_path: Path,
) -> None:
    # Given: every pair of a CPU and a GPU pytest command in one gate of a split row.
    pairs = []
    rows = [row for registry in _registries(tmp_path) for row in _split_rows(registry)]
    for row in rows:
        for gate, commands in row["gates"].items():
            routes = row["development"]["command_routes"][gate]
            marked = [
                (list(command), _marker(list(command))[1], route)
                for command, route in zip(commands, routes, strict=True)
            ]
            pairs += [
                (cpu_command, gpu_command)
                for (cpu_command, cpu_selection, route) in marked
                if route == "cpu" and cpu_selection is not None
                for (gpu_command, gpu_selection, other) in marked
                if other == "gpu" and gpu_selection is not None
            ]
    assert pairs
    for cpu_command, gpu_command in pairs:
        # When: the commands are compared.
        # Then: they are otherwise identical, apart from the declared device variables, and the
        # selections complement each other.
        assert _complement(cpu_command, gpu_command)


_JAX_HOST = [
    "env", "-u", "HIP_VISIBLE_DEVICES", "-u", "ROCR_VISIBLE_DEVICES", "JAX_PLATFORMS=cpu",
    "python", "-m", "pytest", "-m", "not rocm", "src/python/jax/tests",
]  # fmt: skip
_JAX_DEVICE = [
    "env", "JAX_PLATFORMS=rocm", "python", "-m", "pytest", "-m", "rocm", "src/python/jax/tests",
]  # fmt: skip


def test_should_accept_a_split_when_it_differs_only_in_device_variables_and_markers() -> None:
    # Given: the shape of JAX's pair: the host hides the devices, the device test sees them.
    # When: the pair is compared.
    # Then: it is accepted.
    assert _complement(_JAX_HOST, _JAX_DEVICE)


@pytest.mark.parametrize(
    "device",
    (
        [*_JAX_DEVICE[:1], "OMP_NUM_THREADS=1", *_JAX_DEVICE[1:]],
        [*_JAX_DEVICE[:-1], "src/python/jax/other"],
        [*_JAX_DEVICE[:6], "not rocm", *_JAX_DEVICE[7:]],
    ),
    ids=("other-variable", "other-argument", "same-selection"),
)
def test_should_refuse_a_split_when_it_differs_beyond_the_declared_variables(
    device: list[str],
) -> None:
    # Given: a JAX-shaped pair with one further difference.
    # When: the pair is compared.
    # Then: it is refused.
    assert not _complement(_JAX_HOST, device)


@pytest.mark.parametrize(
    ("engine", "route", "accepted", "unsplit"),
    (
        ("python_iree", "cpu", True, False),
        ("python_iree", "gpu", True, False),
        ("rust_burn", "cpu", True, False),
        ("rust_burn", "gpu", False, False),
        ("rust_burn", "cpu", False, True),
        ("rust_educational", "gpu", False, False),
    ),
    ids=(
        "split-cpu",
        "split-gpu",
        "standalone-cpu-allowed",
        "standalone-gpu-refused",
        "unsplit-mixed-refused",
        "cpu-row-refuses-gpu",
    ),
)
def test_should_offer_a_route_only_when_the_row_declares_it(
    tmp_path: Path, engine: str, route: str, accepted: bool, unsplit: bool
) -> None:
    # Given: one selected row from the actual registry or a synthetic unsplit mixed row.
    registry = (
        _registry_with_unsplit_mixed(tmp_path) if unsplit else _registry_with_marker_split(tmp_path)
    )
    rows = registry.select(None, engine)
    # When: the route is required.
    # Then: declared split/standalone routes are accepted; undeclared routes are refused.
    if accepted:
        gpu_routing.require_route(rows, route)
    else:
        with pytest.raises(BuildError, match="scope"):
            gpu_routing.require_route(rows, route)


def test_should_run_every_command_when_no_route_is_requested(tmp_path: Path) -> None:
    # Given: a split mixed row.
    row = _split_rows(_registry_with_marker_split(tmp_path))[0]
    # When: gates are selected without a route.
    gates = gpu_routing.routed_gates(row["gates"], row["development"], None)
    # Then: nothing is filtered.
    assert gates == {gate: tuple(commands) for gate, commands in row["gates"].items()}


@pytest.mark.parametrize(
    ("change", "message"),
    (
        ("cpu-row", "only a mixed row"),
        ("missing-gate", "every registered gate"),
        ("short", "cpu, gpu, both or both_gpu_free per command"),
        ("unknown-route", "cpu, gpu, both or both_gpu_free per command"),
        ("cpu-only", "both cpu and gpu"),
    ),
    ids=("cpu-row", "missing-gate", "short-list", "unknown-route", "no-gpu-command"),
)
def test_should_refuse_the_registry_when_command_routes_are_malformed(
    tmp_path: Path, change: str, message: str
) -> None:
    # Given: the planted marker split with one further planted defect.
    _registry_with_marker_split(tmp_path)
    path = tmp_path / "spec/quality-gates.json"
    document = json.loads(path.read_text())
    rows = {row["component_id"]: row for row in document["components"]}
    routes = rows["python_iree"]["development"]["command_routes"]
    if change == "cpu-row":
        rows["rust_educational"]["development"]["command_routes"] = {"test": ["cpu"]}
    elif change == "missing-gate":
        del routes["lint"]
    elif change == "short":
        routes["test"] = ["cpu"]
    elif change == "unknown-route":
        routes["test"] = ["cpu", "npu"]
    else:
        routes["test"] = ["cpu", "cpu"]
    path.write_text(json.dumps(document))
    # When: the registry is loaded.
    # Then: the planted defect is refused by name.
    with pytest.raises(BuildError, match=message):
        Registry.load(tmp_path)


@pytest.mark.parametrize("route", ("cpu", "gpu"), ids=("cpu", "gpu"))
def test_should_launch_only_the_route_commands_when_the_front_door_selects_a_split_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    # Given: the planted split and an admitted runtime for python_iree.
    registry = _registry_with_marker_split(tmp_path)
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: tmp_path)
    row = next(iter(registry.select(None, "python_iree")))
    # When: the native executor selects the test gate for one route.
    selected, _scope = execution._selected_components(
        registry, registry.select(None, "python_iree"), "test", route
    )
    # Then: exactly that route's test command is launched.
    (component,) = selected
    expected = [
        tuple(command)
        for command, command_route in zip(
            row["gates"]["test"], row["development"]["command_routes"]["test"], strict=True
        )
        if command_route == route
    ]
    assert [tuple(command) for command in component.gates["test"]] == expected
    assert len(expected) == 1


def test_should_run_every_command_when_route_mixed_asserts_the_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the planted split, whose row scope is mixed.
    registry = _registry_with_marker_split(tmp_path)
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: tmp_path)
    row = next(iter(registry.select(None, "python_iree")))
    # When: check selects it with --route mixed, which asserts the scope and filters nothing.
    selected, _scope = execution._selected_components(
        registry, registry.select(None, "python_iree"), "check", "mixed"
    )
    # Then: every registered command of every gate runs; nothing is dropped.
    (component,) = selected
    launched = sum(len(commands) for commands in component.gates.values())
    assert launched == sum(len(commands) for commands in row["gates"].values()) > 0


def test_should_refuse_when_a_route_selects_no_command_of_a_requested_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the planted split, whose lint gate has only CPU commands.
    registry = _registry_with_marker_split(tmp_path)
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: tmp_path)
    # When: lint is requested for the GPU route.
    # Then: the front door refuses, rather than passing a run that launched nothing.
    with pytest.raises(BuildError, match="nothing would run"):
        execution._selected_components(
            registry, registry.select(None, "python_iree"), "lint", "gpu"
        )


@pytest.mark.parametrize("route", ("cpu", "gpu"), ids=("cpu", "gpu"))
def test_should_build_for_either_route_when_the_build_is_declared_for_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    # Given: a split row whose build is declared for both routes.
    registry = _registry_with_built_split(tmp_path)
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: tmp_path)
    row = next(iter(registry.select(None, "rust_burn")))
    # When: check selects it for one route.
    selected, _scope = execution._selected_components(
        registry, registry.select(None, "rust_burn"), "check", route
    )
    # Then: the build runs on that route too, so GPU tests never run against a stale build.
    (component,) = selected
    assert [tuple(command) for command in component.gates["build"]] == [
        tuple(command) for command in row["gates"]["build"]
    ]
