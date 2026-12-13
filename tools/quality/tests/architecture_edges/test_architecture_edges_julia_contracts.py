"""Closed Julia shared-leaf controls for the existing architecture reader."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from kamerton_quality.architecture_edges.architecture_edges_julia import (
    _file_edges,
    _JuliaSources,
    _parse_sources,
)
from kamerton_quality.architecture_edges.architecture_edges_model import (
    RULE_FORBIDDEN,
    ArchitectureEdgeError,
    UnitContext,
    evaluate_edge,
    load_dependency_matrix,
)

_ROOT = Path(__file__).resolve().parents[4]
_PACKAGE = "src/julia/Kamerton"


@pytest.mark.parametrize(
    ("category", "name"),
    (
        pytest.param("import", "using Reactant", id="vendor-import"),
        pytest.param("reference", "Reactant.compile", id="qualified-backend-reference"),
        pytest.param("reference", "run_graph", id="unqualified-graph-reference"),
    ),
)
def test_should_refuse_backend_or_graph_machinery_when_a_leaf_is_designated(
    category: str, name: str
) -> None:
    # Given: a designated JSON leaf and an actual engine graph definition.
    leaf = f"{_PACKAGE}/src/json.jl"
    graph = f"{_PACKAGE}/src/engine_graph.jl"
    sources = _JuliaSources(
        {leaf: "shared:julia_semantics", graph: "engine"},
        dict.fromkeys((leaf, graph), "shared"),
        {"run_graph": {graph}},
        frozenset({leaf}),
    )
    # When: the existing dependency adapter observes the forbidden edge.
    edges, findings = _file_edges(leaf, [(category, 1, name)], sources)
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    context = UnitContext("julia_family", "julia", None, frozenset(), {})
    evaluated = [evaluate_edge(load_dependency_matrix(decision), context, edge) for edge in edges]
    # Then: an import, qualified vendor access, or resolved graph dependency cannot pass.
    assert findings or any(finding is not None for finding in evaluated)


@pytest.mark.parametrize(
    "source",
    (
        pytest.param("using EngineRoute\n", id="engine-import"),
        pytest.param("using OptimizerRoute\n", id="optimizer-import"),
        pytest.param("using KernelRoute\n", id="kernel-import"),
        pytest.param("using Reactant\n", id="backend-import"),
        pytest.param("read_values(entry) = copy(entry.tensor)\n", id="algorithm-method-body"),
        pytest.param("for entry in tensors\n println(entry)\nend\n", id="tensor-iteration"),
    ),
)
def test_should_refuse_algorithm_or_engine_source_when_a_registry_leaf_is_interface_only(
    tmp_path: Path, source: str, staged_test_tools: Path
) -> None:
    # Given: an exact contract leaf containing one forbidden dependency or algorithm.
    relative = f"{_PACKAGE}/src/gradient_registry_contracts.jl"
    package = tmp_path / _PACKAGE
    (package / "src").mkdir(parents=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    (tmp_path / relative).write_text(source, encoding="utf-8")
    sources = _JuliaSources(
        {relative: "shared:julia_registry_contracts"},
        {relative: "shared"},
        {},
        frozenset({relative}),
    )
    # When: the actual parse-only reader emits records for the selected contract path.
    assert staged_test_tools.is_file()
    records = _parse_sources(tmp_path, (relative,))[relative]
    _, findings = _file_edges(relative, records, sources)
    # Then: neither numerical work nor an engine import can enter the shared interface leaf.
    assert any(finding.rule_id == RULE_FORBIDDEN for finding in findings)


@pytest.mark.parametrize("closed", (False, True), ids=("ordinary-path", "closed-locator"))
def test_should_resolve_exact_host_when_julia_parser_is_launched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, closed: bool
) -> None:
    # Given: a real executable locator; the process below is an explicit nonexecuted unit seam.
    host = tmp_path / "julia"
    host.write_bytes(b"TEST ONLY host locator")
    host.chmod(0o755)
    receipt = tmp_path / "build/coverage/tmp/test-tools.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(
        json.dumps(
            {
                "git_executable": str(host),
                "julia_executable": str(host),
                "schema": "kamerton.coverage-test-tools/v1",
            }
        )
    )
    monkeypatch.setattr(
        "kamerton_quality.coverage_execution.coverage_environment_hosts.shutil.which",
        lambda _name: None if closed else str(host),
    )
    observed: list[list[str]] = []

    def launch(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        observed.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(
        "kamerton_quality.architecture_edges.architecture_edges_julia.subprocess.run", launch
    )
    # When: the existing adapter resolves its host without changing child PATH/environment.
    records = _parse_sources(tmp_path, ())
    # Then: both routes select the exact host and retain the parse-only argv.
    assert records == {}
    assert observed == [
        [
            str(host),
            "--startup-file=no",
            "--history-file=no",
            "--project=@stdlib",
            "--threads=1",
            str(tmp_path / _PACKAGE / "source_audit.jl"),
            "--dependencies",
        ]
    ]


@pytest.mark.parametrize(
    "mutation",
    ("missing", "malformed", "unknown", "relative", "symlink"),
    ids=("missing", "malformed", "unknown", "relative", "symlink"),
)
def test_should_refuse_host_before_launch_when_closed_julia_locator_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    # Given: no PATH fallback and an absent, malformed or unsafe local host locator.
    host = tmp_path / "julia"
    host.write_bytes(b"TEST ONLY host locator")
    host.chmod(0o755)
    receipt = tmp_path / "build/coverage/tmp/test-tools.json"
    receipt.parent.mkdir(parents=True)
    document: dict[str, object] = {
        "git_executable": str(host),
        "julia_executable": str(host),
        "schema": "kamerton.coverage-test-tools/v1",
    }
    if mutation == "unknown":
        document["unknown_host"] = str(host)
    elif mutation == "relative":
        document["julia_executable"] = "julia"
    elif mutation == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(host)
        document["julia_executable"] = str(alias)
    if mutation != "missing":
        receipt.write_text("{" if mutation == "malformed" else json.dumps(document))
    monkeypatch.setattr(
        "kamerton_quality.coverage_execution.coverage_environment_hosts.shutil.which",
        lambda _name: None,
    )
    # When: the adapter attempts host selection without invoking any parser.
    with pytest.raises(ArchitectureEdgeError, match="requires the pinned Julia"):
        _parse_sources(tmp_path, ())
    # Then: failure remains the existing architecture boundary, not a silent skip.
    assert host.read_bytes() == b"TEST ONLY host locator"
