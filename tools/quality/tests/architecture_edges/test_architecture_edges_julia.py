"""Julia admission controls preserve the existing edge matrix without executing source."""

import json
import shutil
from pathlib import Path

import pytest
from kamerton_quality.architecture_edges.architecture_edges_julia import (
    _file_edges,
    _JuliaSources,
    audit_julia_layout,
)
from kamerton_quality.architecture_edges.architecture_edges_julia_contracts import (
    _shared_semantic_modules,
)
from kamerton_quality.architecture_edges.architecture_edges_model import (
    KIND_ENGINE,
    KIND_ROLE,
    KIND_SHARED,
    KIND_UNCLASSIFIED,
    ROLE_COMPOSITION_ROOT,
    RULE_FORBIDDEN,
    RULE_UNCLASSIFIED,
    ArchitectureEdgeError,
    EdgeFinding,
    SharedPackage,
    UnitContext,
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_units import LayoutInput

_ROOT = Path(__file__).resolve().parents[4]
_PACKAGE = "src/julia/Kamerton"


def test_should_reject_incomplete_source_census_when_local_package_source_is_omitted(
    tmp_path: Path, staged_test_tools: Path
) -> None:
    # Given: the package root with two source leaves, but a layout omitting one source leaf.
    declared = "src/julia/Kamerton/src/declared.jl"
    omitted = "src/julia/Kamerton/src/omitted.jl"
    for path in (declared, omitted):
        source = tmp_path / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("const fixture_value = 1\n", encoding="utf-8")
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", tmp_path / _PACKAGE / "source_audit.jl")
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    document = {
        "facade_paths": [{"facade_id": "kernels", "paths": [declared]}],
        "backend_adapter_paths": {},
        "production_support_paths": [],
        "engines": [],
        "source_ownership_entries": [{"path": "src/julia", "owner": "shared"}],
    }
    layout = LayoutInput(
        tmp_path,
        document,
        "fixture-layout.json",
        frozenset(),
        {"normative_value": {}},
        load_dependency_matrix(decision),
    )
    # When: the existing native parser and complete census audit the package root.
    assert staged_test_tools.is_file()
    findings = [row for row in audit_julia_layout(layout) if isinstance(row, EdgeFinding)]
    # Then: an omitted package source leaf cannot disappear from admission.
    assert [(finding.rule_id, finding.path) for finding in findings] == [
        (RULE_UNCLASSIFIED, omitted)
    ]


@pytest.mark.parametrize(
    ("category", "name", "kind", "role", "source_role"),
    (
        pytest.param("reference", "Kamerton.run", KIND_ROLE, "runner", "kernels", id="role-call"),
        pytest.param("reference", "Kamerton.other", KIND_ENGINE, "", "kernels", id="foreign-call"),
        pytest.param(
            "import",
            "import Kamerton:\n    other\n",
            KIND_ENGINE,
            "",
            ROLE_COMPOSITION_ROOT,
            id="multiline-foreign-import",
        ),
        pytest.param(
            "reference",
            "Kamerton.unknown",
            KIND_UNCLASSIFIED,
            "",
            "kernels",
            id="unknown-call",
        ),
        pytest.param("include", "runner.jl", KIND_ROLE, "runner", "kernels", id="upward-include"),
        pytest.param(
            "include", "../runner.jl", KIND_ROLE, "runner", "kernels", id="sibling-upward-include"
        ),
        pytest.param("include", "other.jl", KIND_ENGINE, "", "kernels", id="foreign-include"),
        pytest.param(
            "include", "../other.jl", KIND_ENGINE, "", "kernels", id="sibling-foreign-include"
        ),
        pytest.param(
            "include", "other.jl", KIND_ROLE, "kernels", ROLE_COMPOSITION_ROOT, id="root-include"
        ),
        pytest.param(
            "reference",
            "Kamerton.other",
            KIND_ENGINE,
            "",
            ROLE_COMPOSITION_ROOT,
            id="root-foreign-call",
        ),
        pytest.param(
            "import",
            "using Kamerton: other",
            KIND_ENGINE,
            "",
            ROLE_COMPOSITION_ROOT,
            id="root-foreign-import",
        ),
    ),
)
def test_should_preserve_cross_facade_and_cross_engine_edges_when_sources_have_distinct_owners(
    category: str, name: str, kind: str, role: str, source_role: str
) -> None:
    # Given: declared facades and separately owned engine implementations.
    paths = tuple(f"{_PACKAGE}/src/{file}.jl" for file in ("kernels", "runner", "other"))
    if name.startswith("../"):
        paths = (f"{_PACKAGE}/src/operators/kernels.jl", *paths[1:])
    sources = _JuliaSources(
        dict(zip(paths, (source_role, "runner", "kernels"), strict=True)),
        dict(zip(paths, ("engine:alpha", "shared", "engine:beta"), strict=True)),
        {"run": {paths[1]}, "other": {paths[2]}},
    )
    # When: the existing reader resolves the actual dependency record.
    edges, findings = _file_edges(paths[0], [(category, 1, name)], sources)
    # Then: matrix rejection survives classification, except lawful root composition.
    assert not findings
    assert edges[0].target.kind == kind
    assert edges[0].target.role == role
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    context = UnitContext("alpha", "julia", "alpha", frozenset({"alpha"}), {})
    finding = evaluate_edge(load_dependency_matrix(decision), context, edges[0])
    assert (finding is None) == (source_role == ROLE_COMPOSITION_ROOT and category == "include")


@pytest.mark.parametrize(
    "category,name",
    (
        pytest.param("unsupported", "dynamic include", id="dynamic-source"),
        pytest.param("include", "missing.jl", id="missing-source"),
        pytest.param("include", "../missing.jl", id="missing-sibling"),
        pytest.param("include", "../../../../../../outside.jl", id="outside-root"),
    ),
)
def test_should_reject_dependencies_when_source_is_unsupported_or_unclassified(
    category: str, name: str
) -> None:
    # Given: a classified numerical owner, without an admitted dependency target.
    path = f"{_PACKAGE}/src/kernels.jl"
    # When: the dependency is dynamic or has no exact classified source.
    edges, findings = _file_edges(
        path, [(category, 1, name)], _JuliaSources({path: "kernels"}, {path: "shared"}, {})
    )
    # Then: the reader reports the existing unclassified rule instead of dropping it.
    assert not edges
    assert findings[0].rule_id == RULE_UNCLASSIFIED


@pytest.mark.parametrize(
    ("source_role", "allowed"),
    (
        pytest.param(ROLE_COMPOSITION_ROOT, True, id="package-composition"),
        pytest.param("kernels", False, id="numerical-core-imports-root"),
    ),
)
def test_should_classify_the_exact_package_root_when_a_consumer_imports_it(
    source_role: str, allowed: bool
) -> None:
    # Given: only the package itself is the composition root, not its unknown members.
    path = f"{_PACKAGE}/entry.jl"
    sources = _JuliaSources({path: source_role}, {path: "shared"}, {})
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    context = UnitContext("julia_family", "julia", None, frozenset(), {})
    # When: the existing reader resolves the exact root and an undeclared member.
    edges, findings = _file_edges(
        path,
        [("import", 1, "using Kamerton"), ("reference", 2, "Kamerton.unknown")],
        sources,
    )
    matrix = load_dependency_matrix(decision)
    # Then: a composition entry may import the root, but neither illegal edge is hidden.
    assert not findings
    assert edges[0].target.role == ROLE_COMPOSITION_ROOT
    assert (evaluate_edge(matrix, context, edges[0]) is None) == allowed
    assert edges[1].target.kind == KIND_UNCLASSIFIED


@pytest.mark.parametrize(
    ("consumer", "target", "allowed"),
    (
        pytest.param("parameter", "errors", True, id="parameter-errors"),
        pytest.param(
            "gradient", "parameter_registry_contracts", True, id="gradient-parameter-port"
        ),
        pytest.param(
            "parameter", "gradient_registry_contracts", False, id="parameter-upward-gradient"
        ),
        pytest.param("gradient", "json", False, id="contract-protocol-algorithms"),
    ),
)
def test_should_enforce_declared_registry_dependencies_when_contract_leaves_reference_values(
    consumer: str, target: str, allowed: bool
) -> None:
    # Given: the exact interface leaves and separately designated semantic leaves.
    path = f"{_PACKAGE}/src/{consumer}_registry_contracts.jl"
    target_path = f"{_PACKAGE}/src/{target}.jl"
    paths = frozenset({path, target_path})
    roles = {
        item: "shared:julia_registry_contracts"
        if "registry_contracts" in item
        else "shared:julia_semantics"
        for item in paths
    }
    sources = _JuliaSources(
        roles, dict.fromkeys(paths, "shared"), {"ContractValue": {target_path}}, paths
    )
    # When: the existing reader checks a real dependency against the closed dependency set.
    _, findings = _file_edges(path, [("reference", 1, "ContractValue")], sources)
    # Then: only errors and the gradient-to-parameter interface edge are accepted.
    assert (not findings) == allowed
    assert all(finding.rule_id == RULE_FORBIDDEN for finding in findings)


@pytest.mark.parametrize(
    "statement",
    (
        "import Kamerton:",
        "import Kamerton: run,,",
        "import Kamerton::run",
        "import Kamerton: run,",
    ),
    ids=("missing-symbol", "extra-comma", "extra-colon", "terminal-comma"),
)
def test_should_refuse_malformed_import_projection_when_no_static_target_is_complete(
    statement: str,
) -> None:
    # Given: a corrupted import record from an otherwise classified source.
    path = f"{_PACKAGE}/src/fixture.jl"
    sources = _JuliaSources({path: "runner"}, {path: "shared"}, {"run": {path}})
    # When: the existing projection attempts exact symbol/alias binding.
    edges, findings = _file_edges(path, [("import", 1, statement)], sources)
    # Then: incomplete or extra delimiters remain unclassified, not discarded.
    assert not edges
    assert [finding.rule_id for finding in findings] == [RULE_UNCLASSIFIED]


def test_should_admit_only_three_semantic_leaves_when_the_designation_is_exact() -> None:
    # Given: the prospective closed designation, not a source-directory exemption.
    paths = frozenset(f"{_PACKAGE}/src/{name}.jl" for name in ("errors", "json", "process_extent"))
    projection = {
        "shared_packages": [
            {
                "package_id": "Kamerton",
                "designated_modules": sorted(paths),
                "role": (
                    "backend-free semantic types, strict protocol JSON "
                    "and checked descriptor values"
                ),
            }
        ]
    }
    decision = {"normative_value": {"julia_family_projection": projection}}
    # When: an ordinary configuration consumer references the exact JSON leaf.
    assert _shared_semantic_modules(decision) == paths
    consumer = f"{_PACKAGE}/src/config_codec.jl"
    json_path = f"{_PACKAGE}/src/json.jl"
    sources = _JuliaSources(
        {consumer: "configuration", **dict.fromkeys(paths, "shared:julia_semantics")},
        dict.fromkeys(paths | {consumer}, "shared"),
        {"_parse_json": {json_path}},
        paths,
    )
    edges, findings = _file_edges(consumer, [("reference", 1, "_parse_json")], sources)
    context = UnitContext(
        "julia_family",
        "julia",
        None,
        frozenset(),
        {"julia_semantics": SharedPackage("Kamerton", designated_modules=paths)},
    )
    matrix = load_dependency_matrix(
        json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    )
    # Then: exact path identity reaches the existing SharedPackage reader; directory aliases fail.
    assert not findings
    assert edges[0].target.kind == KIND_SHARED
    assert edges[0].target.name == json_path
    assert evaluate_edge(matrix, context, edges[0]) is None
    projection["shared_packages"][0]["designated_modules"] = sorted(paths | {f"{_PACKAGE}/src/"})
    with pytest.raises(ArchitectureEdgeError, match="closed three leaves"):
        _shared_semantic_modules(decision)


@pytest.mark.parametrize(
    ("declaration_owner", "expected_kind"),
    (
        pytest.param("shared", KIND_ROLE, id="declared-neutral-runner-port"),
        pytest.param("engine:alpha", KIND_ENGINE, id="foreign-owned-declared-port"),
        pytest.param(None, KIND_UNCLASSIFIED, id="undeclared-cross-owner-overloads"),
    ),
)
def test_should_bind_generic_ports_when_a_declaration_defines_the_owner(
    declaration_owner: str | None, expected_kind: str
) -> None:
    # Given: two owned implementations, and only an explicitly declared generic is a port.
    consumer, neutral, first, second = (
        f"{_PACKAGE}/src/{name}.jl" for name in ("consumer", "ports", "first", "second")
    )
    owners = {
        consumer: "engine:beta",
        neutral: declaration_owner or "shared",
        first: "engine:alpha",
        second: "engine:beta",
    }
    declarations = {} if declaration_owner is None else {"execute_port": {neutral}}
    sources = _JuliaSources(
        dict.fromkeys(owners, "runner"),
        owners,
        {"execute_port": {first, second}},
        declarations=declarations,
    )
    # When: a real reference joins the declared owner, never an arbitrary overload.
    edges, findings = _file_edges(consumer, [("reference", 1, "execute_port")], sources)
    context = UnitContext("beta", "julia", "beta", frozenset(), {})
    matrix = load_dependency_matrix(
        json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    )
    # Then: the neutral runner port is allowed, foreign or ambiguous ownership still fails.
    assert not findings
    assert edges[0].target.kind == expected_kind
    assert (evaluate_edge(matrix, context, edges[0]) is None) == (declaration_owner == "shared")
