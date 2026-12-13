"""Conservative test-body and import-block boundaries using the existing language adapters."""

from __future__ import annotations

import ast
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

from kamerton_build import shared_tools

from ..coverage_execution.coverage_environment_hosts import selected_test_executable
from ..csharp.audit import mask_csharp_non_code
from ..source_audit.mojo_source_spans import mojo_source_spans
from ..source_audit.source_audit_lexical import _csharp_tests
from ..source_audit.source_audit_rust_lexical import (
    attributes_before,
    mask_rust_non_code,
    rust_attributes,
    rust_source_spans,
)
from ..test_contracts.cpp_test_contract import _tests, mask_cpp_non_code
from ..test_contracts.julia_test_contract import _NATIVE
from .duplication_reports import CloneSite, DuplicationError, retain_clone_groups
from .import_blocks import (
    ImportLayout,
    has_minimum_code_tokens,
    import_layout,
    is_import_block,
    julia_layout,
)
from .numeric_tables import cpp_code_layout, is_cpp_numeric_table

Bounds = tuple[tuple[int, int], ...]
_JULIA_RANGE_FIELDS = 2
_JULIA_IMPORT_FIELDS = 3
_JULIA_HEADER = _NATIVE.split("function names(node)", 1)[0]
# Reuse the existing native JuliaSyntax testset identity, including quoted-code exclusion.
_JULIA_BOUNDARIES = (
    _JULIA_HEADER
    + r"""
function visit(index, node, source)
    kind(node) == "quote" && return
    if is_testset(node)
        stop = syntax.last_byte(node)
        ending = count(==(0x0a), codeunits(source)[1:stop]) + 1
        println(index, '\t', syntax.source_line(node), '\t', ending)
        return
    end
    for child in children(node)
        visit(index, child, source)
    end
end
for (index, path) in enumerate(ARGS)
    source = read(path, String)
    visit(index, syntax.parseall(syntax.SyntaxNode, source; filename=path), source)
    println(index, "\tcomplete")
end
"""
)
# The same parser's using/import statements and comment tokens, as one-based byte ranges.
_JULIA_IMPORTS = (
    _JULIA_HEADER
    + r"""
function visit(index, node)
    if kind(node) in ("using", "import")
        println(index, "\timport\t", syntax.first_byte(node), '\t', syntax.last_byte(node))
        return
    end
    for child in children(node)
        visit(index, child)
    end
end
for (index, path) in enumerate(ARGS)
    source = read(path, String)
    visit(index, syntax.parseall(syntax.SyntaxNode, source; filename=path))
    for token in syntax.tokenize(source)
        kind(token) == "Comment" || continue
        println(index, "\tcomment\t", first(token.range), '\t', last(token.range))
    end
    println(index, "\tcomplete")
end
"""
)


def _python_bounds(source: str) -> Bounds:
    tree = ast.parse(source)
    bounds = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            ("test_", "should_")
        ):
            start = min(
                (decorator.lineno for decorator in node.decorator_list), default=node.lineno
            )
            bounds.append((start, node.end_lineno or node.lineno))
        elif (
            isinstance(node, ast.ClassDef)
            and node.name.startswith(("Test", "When"))
            and any(
                isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name.startswith(("test_", "should_"))
                for child in node.body
            )
        ):
            bounds.append((node.lineno, node.end_lineno or node.lineno))
    return tuple(bounds)


def _rust_bounds(source: str) -> Bounds:
    masked = mask_rust_non_code(source)
    parsed_attributes = rust_attributes(source, masked=masked)
    bounds = []
    for span in rust_source_spans(masked):
        attributes = attributes_before(
            source, span.start_offset, masked=masked, attributes=parsed_attributes
        )
        if any(
            attribute.name in {"test", "tokio::test"}
            or re.fullmatch(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]", attribute.code)
            for attribute in attributes
        ):
            start = min(
                (attribute.line_number for attribute in attributes), default=span.line_number
            )
            bounds.append((start, span.line_number + span.line_count - 1))
    return tuple(bounds)


def _julia_records(script: str, paths: Sequence[Path], role: str) -> list[tuple[int, list[str]]]:
    """Run one native Julia parser script; every file must report its completion once."""
    executable = selected_test_executable(Path(__file__).resolve().parents[5], "julia")
    try:
        environment = shared_tools.julia_child_environment(shared_tools.CHECKOUT_ROOT)
    except shared_tools.SharedToolError as error:
        raise DuplicationError(f"Julia {role} parser has no depot: {error}") from error
    result = subprocess.run(
        (
            executable,
            "--startup-file=no",
            "--history-file=no",
            "--project=@stdlib",
            "--threads=1",
            "-e",
            script,
            *(str(path) for path in paths),
        ),
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=120,
        env=environment,
    )
    if result.returncode or result.stderr:
        raise DuplicationError(f"Julia {role} parser failed: " + result.stderr)
    records: list[tuple[int, list[str]]] = []
    completed: set[int] = set()
    for record in result.stdout.splitlines():
        fields = record.split("\t")
        if not fields[0].isdecimal() or not 1 <= int(fields[0]) <= len(paths):
            raise DuplicationError(f"Julia {role} parser emitted an unknown record")
        index = int(fields[0]) - 1
        if index in completed:
            raise DuplicationError(f"Julia {role} parser emitted a closed file")
        if fields[1:] == ["complete"]:
            completed.add(index)
        else:
            records.append((index, fields[1:]))
    if completed != set(range(len(paths))):
        raise DuplicationError(f"Julia {role} parser omitted completion")
    return records


def _julia_bounds(root: Path, paths: Sequence[Path]) -> dict[str, Bounds]:
    bounds: dict[str, list[tuple[int, int]]] = {
        path.relative_to(root).as_posix(): [] for path in paths
    }
    for index, fields in _julia_records(_JULIA_BOUNDARIES, paths, "test boundary"):
        if len(fields) != _JULIA_RANGE_FIELDS or not all(field.isdecimal() for field in fields):
            raise DuplicationError("Julia test boundary parser emitted an unknown record")
        bounds[paths[index].relative_to(root).as_posix()].append((int(fields[0]), int(fields[1])))
    return {path: tuple(spans) for path, spans in bounds.items()}


def _julia_import_layouts(root: Path, paths: Sequence[str]) -> dict[str, ImportLayout]:
    files = tuple(root / path for path in paths)
    ranges: list[dict[str, list[tuple[int, int]]]] = [{"import": [], "comment": []} for _ in paths]
    for index, fields in _julia_records(_JULIA_IMPORTS, files, "import"):
        if (
            len(fields) != _JULIA_IMPORT_FIELDS
            or fields[0] not in ranges[index]
            or not all(field.isdecimal() for field in fields[1:])
        ):
            raise DuplicationError("Julia import parser emitted an unknown record")
        ranges[index][fields[0]].append((int(fields[1]), int(fields[2])))
    return {
        path: julia_layout(source.read_text(encoding="utf-8"), found["import"], found["comment"])
        for path, source, found in zip(paths, files, ranges, strict=True)
    }


def test_bounds(root: Path, language: str, relative: str) -> Bounds:
    path = root / relative
    source = path.read_text(encoding="utf-8")
    if language == "python":
        bounds = _python_bounds(source)
    elif language == "rust":
        bounds = _rust_bounds(source)
    elif language == "cs":
        bounds = tuple(
            (test.span.line_number, test.span.line_number + test.span.line_count - 1)
            for test in _csharp_tests(source, mask_csharp_non_code(source))
        )
    elif language == "cpp":
        bounds = tuple(
            (test.line, source.count("\n", 0, test.end - 1) + 1)
            for test in _tests(source, mask_cpp_non_code(source))
        )
    elif language == "julia":
        bounds = _julia_bounds(root, (path,))[relative]
    elif language == "mojo":
        bounds = tuple(
            (span.line_number, span.line_number + span.line_count - 1)
            for span in mojo_source_spans(source)
            if span.kind == "function" and span.name.startswith("test_")
        )
    else:
        raise DuplicationError("test filter language is unsupported")
    length = len(source.splitlines())
    if any(first < 1 or last < first or last > length for first, last in bounds):
        raise DuplicationError("test filter emitted an out-of-source boundary")
    return bounds


def production_groups(
    root: Path, language: str, groups: Sequence[frozenset[CloneSite]]
) -> tuple[frozenset[CloneSite], ...]:
    """Ignore only wholly test-body occurrences; ambiguous/mixed spans remain enforced."""
    return production_groups_with_counts(root, language, groups)[0]


def production_groups_with_counts(
    root: Path, language: str, groups: Sequence[frozenset[CloneSite]]
) -> tuple[tuple[frozenset[CloneSite], ...], dict[str, int]]:
    """Keep the same filter plus production/test span counts; raw tool reports remain retained."""
    paths = {site.path for group in groups for site in group}
    boundaries = (
        _julia_bounds(root, tuple(root / path for path in sorted(paths)))
        if language == "julia" and paths
        else {path: test_bounds(root, language, path) for path in sorted(paths)}
    )
    sites = set().union(*groups) if groups else set()
    tests = {
        site
        for site in sites
        if any(first <= site.start <= site.end <= last for first, last in boundaries[site.path])
    }
    return retain_clone_groups(groups, tests), {
        "production_clone_occurrences": len(sites - tests),
        "test_clone_occurrences": len(tests),
    }


def import_block_groups(
    root: Path, language: str, groups: Sequence[frozenset[CloneSite]]
) -> tuple[tuple[frozenset[CloneSite], ...], int]:
    """Drop import-block occurrences; a group stays only with two other occurrences left."""
    paths = sorted({site.path for group in groups for site in group})
    if language == "julia" and paths:
        layouts = _julia_import_layouts(root, paths)
    else:
        layouts = {}
        for path in paths:
            try:
                layouts[path] = import_layout(language, (root / path).read_text(encoding="utf-8"))
            except DuplicationError as error:
                raise DuplicationError(f"{path}: {error}") from error
    sites = set().union(*groups) if groups else set()
    imports = {site for site in sites if is_import_block(layouts[site.path], site)}
    return retain_clone_groups(groups, imports), len(imports)


def cpp_jscpd_code_groups(
    root: Path, groups: Sequence[frozenset[CloneSite]], primary: Sequence[frozenset[CloneSite]]
) -> tuple[frozenset[CloneSite], ...]:
    """jscpd counts comment text toward its 75-token minimum; CPD and this check do not.

    An occurrence reported only by jscpd, with no CPD occurrence of the same span, is skipped when,
    with comments set aside, fewer than 75 tokens remain, counted as the import rule counts them:
    each run of letters, digits and underscores is one token, and so is every other visible
    character. A clone group is dropped only when fewer than two other occurrences remain.
    """
    cpd_sites = {site for group in primary for site in group}
    secondary_only = {site for group in groups for site in group} - cpd_sites
    layouts = {
        path: import_layout("cpp", (root / path).read_text(encoding="utf-8"))
        for path in {site.path for site in secondary_only}
    }
    short = {
        site for site in secondary_only if not has_minimum_code_tokens(layouts[site.path], site)
    }
    return retain_clone_groups(groups, short)


def numeric_table_groups(
    root: Path, language: str, groups: Sequence[frozenset[CloneSite]]
) -> tuple[tuple[frozenset[CloneSite], ...], int]:
    """Drop C++ numeric-literal-table occurrences; fail closed unless fewer than two others stay."""
    if language != "cpp" or not groups:
        return tuple(groups), 0
    paths = sorted({site.path for group in groups for site in group})
    layouts = {path: cpp_code_layout((root / path).read_text(encoding="utf-8")) for path in paths}
    sites = set().union(*groups)
    tables = {site for site in sites if is_cpp_numeric_table(layouts[site.path], site)}
    return retain_clone_groups(groups, tables), len(tables)
