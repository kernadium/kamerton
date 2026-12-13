"""python_iree's Python host qualifier never admits foreign optimizer programs."""

import json
from pathlib import Path

import pytest
from kamerton_quality.architecture_edges.architecture_edges_model import (
    KIND_ROLE,
    RULE_FORBIDDEN,
    DependencyTarget,
    SourceEdge,
    UnitContext,
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_python import (
    PythonUnitSpec,
    python_file_edges,
    python_file_roles,
)
from kamerton_quality.manual_core._manual_core_scopes import _optimizer_device_role
from kamerton_quality.manual_core.manual_core_optimizer_device import (
    optimizer_device_python_findings,
)

_ROOT = Path(__file__).resolve().parents[4]


def _exception_families(item: dict[str, object]) -> list[str]:
    values = item.get("consumer_family_ids", [])
    assert isinstance(values, list)
    return [str(value) for value in values]


@pytest.mark.parametrize(
    ("engine", "family"),
    (
        pytest.param("python_jax", "python_jax", id="jax-without-own-exception"),
        pytest.param("python_triton", "python_triton", id="triton-without-own-exception"),
    ),
)
def test_should_refuse_own_optimizer_edge_when_only_iree_qualifier_remains(
    engine: str, family: str
) -> None:
    # Given: a native adapter-to-own-optimizer edge, not a foreign engine import.
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    row = next(
        item
        for item in decision["normative_value"]["allowed_dependency_edges"]
        if item["owner"] == "backend_adapter"
    )
    exceptions = row["named_projection_scoped_exceptions"]
    own = [item for item in exceptions if family in _exception_families(item)]
    assert len(own) == 1
    row["named_projection_scoped_exceptions"] = [item for item in exceptions if item not in own]
    iree = next(
        item
        for item in row["named_projection_scoped_exceptions"]
        if _exception_families(item) == ["python_iree"]
    )
    iree["projection_id"] = "python"
    matrix = load_dependency_matrix(decision)
    edge = SourceEdge(
        "native-adapter.py",
        1,
        "backend_adapter",
        DependencyTarget(KIND_ROLE, "own-port", "optimizer"),
    )
    # When: the same Python-projection edge is evaluated for python_iree and the other consumer.
    admitted = evaluate_edge(
        matrix,
        UnitContext("python_iree", "python", "python_iree", frozenset({"python_iree"}), {}),
        edge,
    )
    refused = evaluate_edge(
        matrix, UnitContext(engine, "python", engine, frozenset({family}), {}), edge
    )
    # Then: only the exact python_iree family qualifier admits the own-optimizer edge.
    assert admitted is None
    assert refused is not None
    assert refused.rule_id == RULE_FORBIDDEN


@pytest.mark.parametrize(
    ("package", "family"),
    (
        pytest.param("iree", "python_iree", id="own-iree-port"),
        pytest.param("jax", "python_jax", id="foreign-jax-port"),
        pytest.param("triton", "python_triton", id="foreign-triton-port"),
    ),
)
@pytest.mark.parametrize(
    "source_role",
    (
        pytest.param("optimizer", id="optimizer-host"),
        pytest.param("backend_adapter", id="native-adapter"),
    ),
)
def test_should_admit_only_own_iree_program_when_python_host_qualifier_is_proposed(
    tmp_path: Path, package: str, family: str, source_role: str
) -> None:
    # Given: actual native imports of the python_iree program, including two foreign consumers.
    roots = {name: tmp_path / f"kamerton_{name}" for name in ("iree", "jax", "triton")}
    for root in roots.values():
        root.mkdir()
        (root / "__init__.py").write_text("", encoding="utf-8")
    program = roots["iree"] / "optimizer/device_program"
    program.mkdir(parents=True)
    (program / "__init__.py").write_text("", encoding="utf-8")
    parent = "optimizer" if source_role == "optimizer" else "_internal"
    source = roots[package] / parent / "host.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "from kamerton_iree.optimizer.device_program import program_entry\n",
        encoding="utf-8",
    )
    spec = PythonUnitSpec(
        package_name=f"kamerton_{package}",
        package_root=roots[package],
        role_paths=(
            (roots[package] / "optimizer", "optimizer"),
            (roots[package] / "_internal", "backend_adapter"),
        ),
        package_roots={f"kamerton_{name}": root for name, root in roots.items()},
        shared_names=frozenset(),
        engine_names=frozenset(f"kamerton_{name}" for name in roots if name != package),
        local_names=frozenset(),
    )
    file_role = next(row for row in python_file_roles(spec) if row.path == source)
    edges = tuple(python_file_edges(spec, file_role, tmp_path))
    context = UnitContext(
        f"python_{package}", "python", f"python_{package}", frozenset({family}), {}
    )
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    for index in (6, 9):
        decision["normative_value"]["allowed_dependency_edges"][index][
            "named_projection_scoped_exceptions"
        ][7]["projection_id"] = "stablehlo_iree"
    decision["normative_value"]["facades"][6]["projection_scoped_dependencies"][7][
        "projection_id"
    ] = "stablehlo_iree"
    original = load_dependency_matrix(decision)
    # When: precisely the three approved host qualifiers change, not the device projection.
    normative = decision["normative_value"]
    for index in (6, 9):
        row = normative["allowed_dependency_edges"][index]["named_projection_scoped_exceptions"][7]
        assert _exception_families(row) == ["python_iree"]
        row["projection_id"] = "python"
    normative["facades"][6]["projection_scoped_dependencies"][7]["projection_id"] = "python"
    proposed = load_dependency_matrix(decision)
    # Then: only python_iree gains the own-port edge; foreign native program imports stay refused.
    assert edges
    # Same-facade optimizer imports were already admitted; only the native
    # adapter's cross-facade own-port import needed this projection correction.
    assert all(evaluate_edge(original, context, edge) is None for edge in edges) == (
        package == "iree" and source_role == "optimizer"
    )
    assert all(evaluate_edge(proposed, context, edge) is None for edge in edges) == (
        package == "iree"
    )
    assert normative["optimizer_device_ports"]["consumers"][7]["projection_id"] == "stablehlo_iree"
    assert normative["projection_facade_matrix"][6]["projection_id"] == "stablehlo_iree"


@pytest.mark.parametrize(
    "namespace",
    (pytest.param("iree", id="iree-sdk"), pytest.param("jax", id="jax-sdk")),
)
def test_should_refuse_sdk_import_when_iree_host_optimizer_is_scanned(
    tmp_path: Path, namespace: str
) -> None:
    # Given: the unchanged python_iree forbidden namespaces and an actual host optimizer import.
    document = json.loads((_ROOT / "spec/manual-core-scopes.json").read_bytes())
    row = next(
        item for item in document["optimizer_device_roles"] if item["engine_id"] == "python_iree"
    )
    role = _optimizer_device_role(row)
    source = tmp_path / role.host_optimizer_selector.roots[0] / "host.py"
    source.parent.mkdir(parents=True)
    source.write_text(f"import {namespace}\n", encoding="utf-8")
    # When: the existing native optimizer source reader classifies the actual import.
    findings = optimizer_device_python_findings(tmp_path, (source,), (role,))
    # Then: changing a host projection qualifier never admits SDK imports to optimizer code.
    assert namespace in role.host_forbidden_namespaces
    assert {item.rule_id for item in findings} == {"MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"}
