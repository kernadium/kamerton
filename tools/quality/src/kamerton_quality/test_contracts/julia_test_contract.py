"""Native parse-only Julia adapter for the existing behavior-test contract."""

from __future__ import annotations

import base64
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kamerton_build import shared_tools

from ..coverage_execution.coverage_environment_hosts import selected_test_executable
from ..gate_registry import RegistryError, validate_quality_registry
from ..source_audit.source_audit_julia import julia_quality_components
from .mutation_spec_test_contract import JULIA_TEST_CONTROL_SOURCE, JULIA_TEST_MUTATION_SOURCES

_NAME = re.compile(r"Should\s+\S.*\swhen\s+\S.*\Z")
_SECTION = re.compile(r"^#\s*(Given|When|Then):\s*(?=[^\n]*[^\W_]).*$", re.MULTILINE)
_RECORD_FIELDS = {"complete": 2, "error": 3, "test": 8}
# The pinned runtime parses and tokenizes without evaluating source or importing Test/backends.
_NATIVE = r"""
using Base64
VERSION == v"1.13.4" || error("Julia test contract requires Julia 1.13.4")
const syntax = Base.JuliaSyntax
children(node) = something(syntax.children(node), ())
kind(node) = string(syntax.kind(node))
text(node) = String(syntax.sourcetext(node))
is_testset(node) = kind(node) == "macrocall" && !isempty(children(node)) &&
    text(first(children(node))) in ("testset", "Test.@testset", "@testset")
function names(node)
    kind(node) == "Identifier" && return Set((text(node),))
    return union(Set{String}(), (names(child) for child in children(node))...)
end
function shape(node)
    is_testset(node) && return "nested_testset"
    kind(node) in ("Integer", "Float", "String", "Char", "string", "true", "false") &&
        return "literal"
    parts = children(node)
    return isempty(parts) ? kind(node) * ":" * text(node) :
        kind(node) * "(" * join((shape(child) for child in parts), ",") * ")"
end
function tolerant(node)
    is_testset(node) && return false
    kind(node) == "Identifier" && text(node) in ("isapprox", "≈", "atol", "rtol") &&
        return true
    return any(tolerant, children(node))
end
function parameter_ids(body, description)
    kind(body) == "for" || return true
    described = names(description)
    for binding in children(first(children(body)))
        kind(binding) == "in" || return false
        values = children(binding)
        variables = kind(first(values)) == "tuple" ? children(first(values)) : (first(values),)
        selected = findall(variable -> text(variable) in described, variables)
        isempty(selected) && return false
        rows = last(values)
        if kind(rows) in ("tuple", "vect")
            labels = String[]
            for row in children(rows)
                columns = kind(row) == "tuple" ? children(row) : (row,)
                maximum(selected) <= length(columns) || return false
                displayed = columns[selected]
                for label in displayed
                    kind(label) == "string" || continue
                    parts = children(label)
                    length(parts) == 1 && kind(first(parts)) == "String" || return false
                    isempty(strip(text(first(parts)))) && return false
                end
                push!(labels, join(text.(displayed), "\0"))
            end
            length(labels) == length(unique(labels)) || return false
        end
    end
    return true
end
function direct_body(node)
    content = collect(codeunits(text(node)))
    function mask_nested(child)
        if is_testset(child)
            start = syntax.first_byte(child) - syntax.first_byte(node) + 1
            stop = syntax.last_byte(child) - syntax.first_byte(node) + 1
            for offset in start:stop
                content[offset] == 0x0a || (content[offset] = 0x20)
            end
        else
            for descendant in children(child)
                mask_nested(descendant)
            end
        end
    end
    for child in children(node)
        mask_nested(child)
    end
    return String(content)
end
function emit_test(index, node)
    parts = children(node)
    descriptions = filter(child -> kind(child) == "string", parts)
    description = isempty(descriptions) ? nothing : first(descriptions)
    body = last(parts)
    body_text = direct_body(body)
    comments = String[]
    for token in syntax.tokenize(body_text)
        string(syntax.kind(token)) == "Comment" || continue
        comment = String(codeunits(body_text)[token.range])
        startswith(comment, "#=") || push!(comments, comment)
    end
    name = description === nothing ? "" : text(description)[2:end-1]
    ids = description !== nothing && parameter_ids(body, description)
    println(join((index, "test", syntax.source_line(node),
        base64encode(name), base64encode(join(comments, "\n")), ids,
        tolerant(body), base64encode(shape(body))), '\t'))
end
function visit(index, node)
    kind(node) == "quote" && return nothing
    is_testset(node) && emit_test(index, node)
    for child in children(node)
        visit(index, child)
    end
    return nothing
end
for (index, path) in enumerate(ARGS)
    try
        tree = syntax.parseall(syntax.SyntaxNode, read(path, String); filename=path)
        visit(index, tree)
        println(index, "\tcomplete")
    catch error
        println(index, "\terror\t", base64encode(sprint(showerror, error)))
    end
end
"""


@dataclass(frozen=True, slots=True)
class JuliaTest:
    path: Path
    line: int
    name: str
    comments: str
    parameter_ids: bool
    tolerant: bool
    shape: str


def julia_test_paths(paths: Sequence[Path]) -> tuple[Path, ...]:
    """Keep the complete Julia test source census, including support and entry files."""

    return tuple(sorted(path for path in paths if path.suffix == ".jl" and "test" in path.parts))


def test_contract_active(repository_root: Path) -> bool:
    """Use the existing authenticated component registry, never a filename heuristic."""

    components = validate_quality_registry(
        repository_root / "spec/quality-gates.json", repository_root
    )
    return bool(julia_quality_components(components))


def _decode(value: str) -> str:
    return base64.b64decode(value, validate=True).decode("utf-8")


def _test_record(path: Path, fields: Sequence[str]) -> JuliaTest:
    if fields[5] not in {"true", "false"} or fields[6] not in {"true", "false"}:
        raise RegistryError("Julia test-contract parser emitted invalid facts")
    return JuliaTest(
        path,
        int(fields[2]),
        _decode(fields[3]),
        _decode(fields[4]),
        fields[5] == "true",
        fields[6] == "true",
        _decode(fields[7]),
    )


def parsed_tests(paths: Sequence[Path]) -> tuple[tuple[JuliaTest, ...], tuple[str, ...]]:
    """Require native completion of every file, never evaluating audited source."""

    try:
        executable = selected_test_executable(Path(__file__).resolve().parents[5], "julia")
        environment = shared_tools.julia_child_environment(shared_tools.CHECKOUT_ROOT)
    except (OSError, RegistryError, shared_tools.SharedToolError) as error:
        raise RegistryError("Julia test-contract parser is unavailable") from error
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise RegistryError("Julia test-contract source is not a regular file")
    process = subprocess.run(
        [
            executable,
            "--startup-file=no",
            "--history-file=no",
            "--project=@stdlib",
            "--threads=1",
            "-e",
            _NATIVE,
            *(str(path) for path in paths),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=environment,
    )
    if process.returncode or process.stderr:
        raise RegistryError("Julia test-contract parser failed: " + process.stderr)
    tests: list[JuliaTest] = []
    findings: list[str] = []
    completed: set[int] = set()
    for record in process.stdout.splitlines():
        fields = record.split("\t")
        index = int(fields[0]) - 1
        if not 0 <= index < len(paths) or index in completed:
            raise RegistryError("Julia test-contract parser emitted an unknown/closed file")
        record_kind = fields[1]
        if len(fields) != _RECORD_FIELDS.get(record_kind):
            raise RegistryError("Julia test-contract parser emitted an unknown record")
        if record_kind == "complete":
            completed.add(index)
        elif record_kind == "error":
            findings.append(f"{paths[index]}:1: TEST_SYNTAX ({_decode(fields[2])})")
            completed.add(index)
        else:
            tests.append(_test_record(paths[index], fields))
    if completed != set(range(len(paths))):
        raise RegistryError("Julia test-contract parser omitted source completion")
    return tuple(tests), tuple(findings)


def julia_test_contract_findings(test_paths: Sequence[Path]) -> tuple[str, ...]:
    """Apply the unchanged test-rule identities to native Julia testset boundaries."""

    return test_findings(*parsed_tests(test_paths))


def test_findings(tests: Sequence[JuliaTest], syntax_findings: Sequence[str]) -> tuple[str, ...]:
    """Apply existing rules to one already-collected native syntax inventory."""

    findings = list(syntax_findings)
    shapes: dict[tuple[Path, str], int] = {}
    for test in tests:
        location = f"{test.path}:{test.line}"
        if _NAME.fullmatch(test.name) is None:
            findings.append(f"{location}: TEST_NAME")
        if tuple(_SECTION.findall(test.comments)) != ("Given", "When", "Then"):
            findings.append(f"{location}: TEST_GIVEN_WHEN_THEN")
        if not test.parameter_ids:
            findings.append(f"{location}: TEST_PARAMETER_IDS")
        if test.tolerant:
            findings.append(f"{location}: TEST_TOLERANCE_REASON")
        identity = (test.path, test.shape)
        if identity in shapes:
            findings.append(f"{location}: TEST_DUPLICATION")
        shapes[identity] = test.line
    if not tests:
        findings.append("TEST_EMPTY: no Julia testset executed")
    return tuple(findings)


def mutation_fired(mutation_id: str, fixture_root: Path) -> bool:
    """Exercise Julia under the same five registered cross-language mutation identities."""

    path = fixture_root / "mutation.jl"
    path.write_text(JULIA_TEST_MUTATION_SOURCES[mutation_id], encoding="utf-8")
    findings = julia_test_contract_findings((path,))
    return bool(findings) and all(item.endswith(f": {mutation_id}") for item in findings)


def run_clean_control(fixture_root: Path) -> None:
    """Require a native positive control whenever Julia is admitted."""

    path = fixture_root / "control.jl"
    path.write_text(JULIA_TEST_CONTROL_SOURCE, encoding="utf-8")
    if julia_test_contract_findings((path,)):
        raise RegistryError("Julia test-contract clean control failed")
