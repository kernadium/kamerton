"""Native Julia AST parsing controls; source fixtures are never evaluated."""

import json
import shutil
from pathlib import Path

import pytest
from kamerton_quality.architecture_edges.architecture_edges_julia import (
    _file_edges,
    _JuliaSources,
    _parse_sources,
)
from kamerton_quality.architecture_edges.architecture_edges_model import (
    KIND_STANDARD_LIBRARY,
    RULE_ADAPTER_BOUNDARY,
    RULE_FORBIDDEN,
    UnitContext,
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.manual_core.manual_core_optimizer_device_julia_lexical import (
    parse_import_targets,
)

_ROOT = Path(__file__).resolve().parents[4]
_PACKAGE = "src/julia/Kamerton"


def test_should_preserve_stdlib_owner_when_a_method_head_extends_base(
    tmp_path: Path, staged_test_tools: Path
) -> None:
    # Given: two local owners extending the same explicit Base generic.
    package = tmp_path / _PACKAGE
    package.mkdir(parents=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    path, other = f"{_PACKAGE}/engine.jl", f"{_PACKAGE}/runner.jl"
    (tmp_path / path).write_text("Base.getindex(value::Owned) = nothing\n", encoding="utf-8")
    # When: the real method head is resolved with both local overload definitions present.
    assert staged_test_tools.is_file()
    records = _parse_sources(tmp_path, (path,))[path]
    sources = _JuliaSources(
        {path: "engine", other: "runner"},
        {path: "shared", other: "shared"},
        {"Base.getindex": {path, other}},
    )
    references = [row for row in records if row[0] == "reference" and row[2] == "Base.getindex"]
    edges, findings = _file_edges(path, references, sources)
    # Then: it is an actual stdlib dependency, neither a runner edge nor an ambiguity waiver.
    assert len(edges) == 1 and not findings
    assert edges[0].target.kind == KIND_STANDARD_LIBRARY and edges[0].target.name == "Base"


@pytest.mark.parametrize(
    "source_role",
    [
        pytest.param("engine", id="engine-role"),
        pytest.param("backend_adapter", id="backend-adapter-role"),
    ],
)
@pytest.mark.parametrize(
    "definition",
    (
        pytest.param("function Kamerton.runner_port(value)\n nothing\nend\n", id="long"),
        pytest.param("Kamerton.runner_port(value) = nothing\n", id="short"),
        pytest.param("Kamerton.runner_port(value::T) where {T} = nothing\n", id="where"),
        pytest.param("import Kamerton: runner_port\nrunner_port(value) = nothing\n", id="imported"),
    ),
)
def test_should_reject_runner_dependency_when_backend_extends_a_generic(
    tmp_path: Path, staged_test_tools: Path, definition: str, source_role: str
) -> None:
    # Given: an empty method extension with no body reference to the runner-owned generic.
    package = tmp_path / _PACKAGE
    package.mkdir(parents=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    path, runner = f"{_PACKAGE}/adapter.jl", f"{_PACKAGE}/runner.jl"
    (tmp_path / path).write_text(definition, encoding="utf-8")
    # When: the existing native extractor and dependency evaluator see the method head.
    assert staged_test_tools.is_file()
    records = _parse_sources(tmp_path, (path,))[path]
    sources = _JuliaSources(
        {path: source_role, runner: "runner"},
        {path: "engine:julia", runner: "shared"},
        {"runner_port": {path}},
        declarations={"runner_port": {runner}},
    )
    references = [
        row for row in records if row[0] == "reference" and row[2].endswith("runner_port")
    ]
    edges, findings = _file_edges(path, references, sources)
    matrix = load_dependency_matrix(
        json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    )
    context = UnitContext("julia", "julia", "julia", frozenset(), {})
    # Then: even the empty extension produces a forbidden edge, not a suppressed baseline.
    assert references and edges and not findings
    assert all(
        (finding := evaluate_edge(matrix, context, edge)) is not None
        and finding.rule_id
        == (RULE_FORBIDDEN if source_role == "engine" else RULE_ADAPTER_BOUNDARY)
        for edge in edges
    )


@pytest.mark.parametrize(
    ("field", "default", "expected"),
    (
        pytest.param("diagnostic_per_sample_losses", "nothing", (), id="bare-default"),
        pytest.param(
            "diagnostic_per_sample_losses::RealFieldType", "nothing", (), id="typed-default"
        ),
        pytest.param(
            "diagnostic_per_sample_losses::RealFieldType",
            "diagnostic_per_sample_losses()",
            ("diagnostic_per_sample_losses",),
            id="same-named-default-call",
        ),
        pytest.param(
            "diagnostic_per_sample_losses",
            "another_diagnostic()",
            ("another_diagnostic",),
            id="other-default-call",
        ),
    ),
)
def test_should_preserve_real_dependencies_when_kwdef_fields_default(
    tmp_path: Path,
    staged_test_tools: Path,
    field: str,
    default: str,
    expected: tuple[str, ...],
) -> None:
    # Given: a field sharing a diagnostics function's name and genuine surrounding dependencies.
    package = tmp_path / _PACKAGE
    package.mkdir(parents=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    relative = f"{_PACKAGE}/fixture.jl"
    (tmp_path / relative).write_text(
        f"Base.@kwdef struct FieldFixture <: RealParent\n    {field} = {default}\nend\n"
        "function surrounding(value::SurroundingType)\n surrounding_dependency(value)\nend\n",
        encoding="utf-8",
    )
    # When: the existing native parser classifies the field, its default and surrounding code.
    assert staged_test_tools.is_file()
    records = _parse_sources(tmp_path, (relative,))[relative]
    references = {name for kind, _, name in records if kind == "reference"}
    names = {"diagnostic_per_sample_losses", "another_diagnostic"}
    diagnostics = f"{_PACKAGE}/src/diagnostics.jl"
    sources = _JuliaSources(
        {relative: "backend_adapter", diagnostics: "diagnostics"},
        {relative: "engine:julia", diagnostics: "shared"},
        {name: {diagnostics} for name in names},
    )
    selected = [row for row in records if row[0] == "reference" and row[2] in names]
    edges, findings = _file_edges(relative, selected, sources)
    matrix = load_dependency_matrix(
        json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    )
    context = UnitContext("julia", "julia", "julia", frozenset(), {})
    forbidden = [evaluate_edge(matrix, context, edge) for edge in edges]
    # Then: bindings never become calls, while actual RHS calls keep their forbidden edges.
    assert references.intersection(names) == set(expected)
    assert {"RealParent", "SurroundingType", "surrounding_dependency"} <= references
    if "::" in field:
        assert "RealFieldType" in references
    assert not findings
    assert len(forbidden) == len(expected)
    assert all(finding is not None and finding.rule_id == RULE_FORBIDDEN for finding in forbidden)


def test_should_parse_current_julia_constructs_when_source_must_not_be_evaluated(
    tmp_path: Path,
    staged_test_tools: Path,
) -> None:
    # Given: native syntax containing an error if the fixture were ever evaluated.
    package = tmp_path / _PACKAGE
    package.mkdir(parents=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    path = f"{_PACKAGE}/fixture.jl"
    (tmp_path / path).write_text(
        'using SHA\ninclude("helper.jl")\nfunction empty end\n'
        "function dense(value::TensorView; mode = 1)\nlocal_value = value\nrun(local_value)\nend\n"
        'error("SOURCE MUST NOT RUN")\ninclude(path)\n'
        "import Kamerton:\n    run,\n    read!\n",
        encoding="utf-8",
    )
    # When: only the existing parse-only adapter reads the source.
    assert staged_test_tools.is_file()
    records = _parse_sources(tmp_path, (path,))[path]
    # Then: real declarations/calls remain visible and dynamic includes fail closed.
    assert ("declaration", 3, "empty") in records
    assert ("definition", 4, "dense") in records
    references = {name for category, _, name in records if category == "reference"}
    assert {"TensorView", "run"} <= references
    assert not {"value", "mode", "local_value"}.intersection(references)
    assert any(
        category == "unsupported" and name == "dynamic include" for category, _, name in records
    )
    sources = _JuliaSources({path: "runner"}, {path: "shared"}, {"run": {path}, "read!": {path}})
    imports = [row for row in records if row[0] == "import"]
    _edges, findings = _file_edges(path, imports, sources)
    assert not findings
    assert {edge.target.name for edge in _edges} == {
        "SHA",
        "Kamerton.run",
        "Kamerton.read!",
    }
    assert parse_import_targets("Kamerton: read!") is None


def test_should_preserve_owned_module_aliases_when_local_arguments_shadow_other_names(
    tmp_path: Path,
    staged_test_tools: Path,
) -> None:
    # Given: the actual family-module alias idiom, an unknown member, and local shadows.
    package = tmp_path / _PACKAGE
    package.mkdir(parents=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    path = f"{_PACKAGE}/fixture.jl"
    (tmp_path / path).write_text(
        "function first(values)\n"
        "    core = Kamerton\n"
        "    core.run(values)\n"
        "    core.unknown(values)\n"
        "    map(core -> captured(core.field), values)\n"
        "    core = values\n"
        "    core.field\n"
        "end\n"
        "function second(core)\n core.field\nend\n",
        encoding="utf-8",
    )
    # When: the existing source-only parser resolves only the exact package alias.
    assert staged_test_tools.is_file()
    records = _parse_sources(tmp_path, (path,))[path]
    references = {name for category, _, name in records if category == "reference"}
    # Then: actual owned/unknown joins remain visible, without treating fields as globals.
    assert {"Kamerton.run", "Kamerton.unknown", "captured"} <= references
    assert not {"core", "core.field", "Kamerton.field"}.intersection(references)


def test_should_register_native_enum_members_when_their_values_reference_globals(
    tmp_path: Path,
    staged_test_tools: Path,
) -> None:
    # Given: the native dtype enum form, including one actual initializer dependency.
    package = tmp_path / _PACKAGE
    package.mkdir(parents=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    path = f"{_PACKAGE}/fixture.jl"
    (tmp_path / path).write_text(
        "@enum NativeDType begin\n FP32\n BF16 = declared_value\nend\n",
        encoding="utf-8",
    )
    # When: parsing enum syntax without macro expansion or source evaluation.
    assert staged_test_tools.is_file()
    records = _parse_sources(tmp_path, (path,))[path]
    definitions = {name for category, _, name in records if category == "definition"}
    references = {name for category, _, name in records if category == "reference"}
    # Then: real declarations and the captured initializer have separate identities.
    assert {"NativeDType", "FP32", "BF16"} <= definitions
    assert "declared_value" in references
    assert not {"NativeDType", "FP32", "BF16"}.intersection(references)


def test_should_distinguish_field_bindings_when_a_subtyped_struct_uses_global_types(
    tmp_path: Path,
    staged_test_tools: Path,
) -> None:
    # Given: fields sharing global function spellings and a real type dependency.
    package = tmp_path / _PACKAGE
    package.mkdir(parents=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    relative = f"{_PACKAGE}/fixture.jl"
    (tmp_path / relative).write_text(
        "struct FieldFixture <: RealParent\n"
        "    identity::RealFieldType\n"
        "    up_projection_row::RealFieldType\n"
        "end\n"
        "function use_global(value)\n    identity(value)\nend\n",
        encoding="utf-8",
    )
    # When: the existing parse-only dependency adapter visits fields and executable code.
    assert staged_test_tools.is_file()
    records = _parse_sources(tmp_path, (relative,))[relative]
    references = [(line, name) for kind, line, name in records if kind == "reference"]
    # Then: fields do not join globals, but type annotations and actual global calls remain.
    assert ("definition", 1, "FieldFixture") in records
    assert (1, "RealParent") in references
    assert (2, "RealFieldType") in references
    assert (3, "RealFieldType") in references
    assert not any(
        line in {2, 3} and name in {"identity", "up_projection_row"} for line, name in references
    )
    assert (6, "identity") in references


def test_should_preserve_captured_globals_when_lambda_arguments_bind_field_names(
    tmp_path: Path,
    staged_test_tools: Path,
) -> None:
    # Given: a bound tuple lambda with fields named like globals, and a real captured global.
    package = tmp_path / _PACKAGE
    package.mkdir(parents=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    relative = f"{_PACKAGE}/fixture.jl"
    (tmp_path / relative).write_text(
        "function use_lambda(values)\n"
        "    map((left, right) -> captured(left.first, right.first), values)\n"
        "    localfn(value) = another_captured(value)\n"
        "    map(values) do entry\n"
        "        localfn(entry.first)\n"
        "    end\n"
        "end\n",
        encoding="utf-8",
    )
    # When: the existing source-only adapter walks the lambda and its surrounding function.
    assert staged_test_tools.is_file()
    records = _parse_sources(tmp_path, (relative,))[relative]
    references = {name for category, _, name in records if category == "reference"}
    # Then: only the captured call remains an actual dependency; no argument fields join globals.
    assert {"captured", "another_captured"} <= references
    assert not {
        "left",
        "right",
        "left.first",
        "right.first",
        "entry",
        "entry.first",
        "localfn",
    }.intersection(references)
    assert not any(
        category in {"definition", "declaration"} and name == "localfn"
        for category, _, name in records
    )


def _evaluate_configuration_edges(
    tmp_path: Path,
    source: str,
) -> tuple[list[tuple[int, str]], list[tuple[str, int, str]]]:
    package = tmp_path / _PACKAGE
    package.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_ROOT / _PACKAGE / "source_audit.jl", package / "source_audit.jl")
    config_path = f"{_PACKAGE}/configuration_fixture.jl"
    diag_path = f"{_PACKAGE}/diagnostics_fixture.jl"
    (tmp_path / config_path).write_text(source, encoding="utf-8")
    records = _parse_sources(tmp_path, (config_path,))[config_path]
    references = [row for row in records if row[0] == "reference"]
    sources = _JuliaSources(
        {config_path: "configuration", diag_path: "diagnostics"},
        {config_path: "shared", diag_path: "shared"},
        {"count": {diag_path}, "DiagnosticRecord": {diag_path}},
    )
    edges, parse_findings = _file_edges(config_path, references, sources)
    assert not parse_findings
    matrix = load_dependency_matrix(
        json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    )
    unit = UnitContext("julia", "julia", "julia", frozenset(), {})
    findings = [
        (finding.rule_id, finding.line, "" if finding.target is None else finding.target.name)
        for edge in edges
        if (finding := evaluate_edge(matrix, unit, edge)) is not None
    ]
    return [(line, name) for _, line, name in references], findings


def test_should_skip_namedtuple_field_names_when_checking_namedtuple_edges(
    tmp_path: Path,
    staged_test_tools: Path,
) -> None:
    # Given: a configuration file with NamedTuple field names matching a diagnostics global,
    # plus planted forbidden global read and forbidden NamedTuple field-type variants.
    assert staged_test_tools.is_file()
    clean_source = (
        "const TOPO = OncePerProcess{@NamedTuple{count::Int, basis::String}}(fn)\n"
        "const BLOCK_TOPO = Base.@NamedTuple begin\n"
        "    count::Int\n"
        "    basis\n"
        "end\n"
        "const RAW_TOPO = NamedTuple{(:count, :basis), Tuple{Int, String}}\n"
    )
    global_read_source = "function bad_read(x)\n    return count(x)\nend\n"
    forbidden_macro_type_source = (
        "const BAD_MACRO = @NamedTuple{count::DiagnosticRecord, basis::String}\n"
    )
    forbidden_raw_type_source = (
        "const BAD_RAW = Core.NamedTuple{(:count, :basis), Tuple{DiagnosticRecord, String}}\n"
    )
    # When: the real Julia dependency parser and ARCH-001 edge evaluator inspect each case.
    clean_refs, clean_findings = _evaluate_configuration_edges(tmp_path, clean_source)
    read_refs, read_findings = _evaluate_configuration_edges(tmp_path, global_read_source)
    macro_refs, macro_findings = _evaluate_configuration_edges(
        tmp_path, forbidden_macro_type_source
    )
    raw_refs, raw_findings = _evaluate_configuration_edges(tmp_path, forbidden_raw_type_source)
    # Then: NamedTuple field names never trigger diagnostics edges, while both real global reads
    # and forbidden field types in @NamedTuple / NamedTuple fail closed as ARCH_EDGE_FORBIDDEN.
    assert not any(name in {"count", "basis"} for _, name in clean_refs)
    assert clean_findings == []
    assert (2, "count") in read_refs
    assert read_findings == [(RULE_FORBIDDEN, 2, "count")]
    assert not any(name in {"count", "basis"} for _, name in macro_refs)
    assert (1, "DiagnosticRecord") in macro_refs
    assert macro_findings == [(RULE_FORBIDDEN, 1, "DiagnosticRecord")]
    assert not any(name in {"count", "basis"} for _, name in raw_refs)
    assert (1, "DiagnosticRecord") in raw_refs
    assert raw_findings == [(RULE_FORBIDDEN, 1, "DiagnosticRecord")]
