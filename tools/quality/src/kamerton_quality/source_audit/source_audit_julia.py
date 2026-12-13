"""Julia syntax adapter for the existing source-span and source-budget reports."""

from __future__ import annotations

import base64
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from kamerton_build import shared_tools

from ..coverage_execution.coverage_environment_hosts import selected_test_executable
from ..gate_registry import QualityComponent, RegistryError, SourceBudgets
from ..manual_core.manual_core_optimizer_device_julia_lexical import lex_julia
from .source_audit import SourceFinding
from .source_audit_spans import SourceSpan
from .source_exceptions import apply_source_exceptions, masked_comments, regular_source_paths

_PARSER = Path(__file__).resolve().parents[5] / "src/julia/Kamerton/source_audit.jl"
_RECORD_FIELDS = {"complete": 2, "error": 3, "code": 3, "function": 6, "class": 6}


@dataclass(frozen=True, slots=True)
class RegisteredJuliaAudit:
    component_ids: tuple[str, ...]
    source_paths: tuple[Path, ...]
    findings: tuple[SourceFinding, ...]


@dataclass(slots=True)
class _ParsedSources:
    spans: dict[Path, list[SourceSpan]]
    positions: dict[Path, tuple[int, ...]]
    completed: set[Path]
    failures: list[SourceFinding]


def julia_quality_components(
    components: Sequence[QualityComponent],
) -> tuple[QualityComponent, ...]:
    return tuple(
        component
        for component in components
        if getattr(component, "path", Path()).parts[:2] == ("src", "julia")
    )


def julia_source_paths(roots: Iterable[Path]) -> tuple[Path, ...]:
    return regular_source_paths(roots, "*.jl")


def _parsed_spans(
    paths: Sequence[Path],
    *,
    code_lines: dict[Path, tuple[int, ...]] | None = None,
) -> tuple[dict[Path, list[SourceSpan]], tuple[SourceFinding, ...]]:
    positions: dict[Path, tuple[int, ...]] = {} if code_lines is None else code_lines
    try:
        executable = selected_test_executable(_PARSER.parents[3], "julia")
        environment = shared_tools.julia_child_environment(shared_tools.CHECKOUT_ROOT)
    except (OSError, RegistryError, shared_tools.SharedToolError) as error:
        raise RegistryError("Julia source audit requires the selected Julia runtime") from error
    try:
        process = subprocess.run(
            [
                executable,
                "--startup-file=no",
                "--history-file=no",
                "--project=@stdlib",
                "--threads=1",
                str(_PARSER),
                *(str(path) for path in paths),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
            env=environment,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RegistryError(f"Julia source parser did not complete: {error}") from error
    records = _ParsedSources({path: [] for path in paths}, positions, set(), [])
    for row in process.stdout.splitlines():
        try:
            _parse_record(row, paths, records)
        except (ValueError, IndexError, UnicodeError) as error:
            raise RegistryError(f"invalid Julia source parser output: {error}") from error
    if records.completed != set(paths):
        raise RegistryError("Julia source parser omitted a requested source")
    return records.spans, tuple(records.failures)


def _parse_record(
    row: str,
    paths: Sequence[Path],
    records: _ParsedSources,
) -> None:
    fields = row.split("\t")
    index = int(fields[0])
    if index < 1 or index > len(paths):
        raise ValueError("source index is outside the requested inventory")
    path = paths[index - 1]
    if len(fields) != _RECORD_FIELDS.get(fields[1]) or path in records.completed:
        raise ValueError("invalid or duplicate parser record")
    if fields[1] == "complete":
        if path not in records.positions:
            raise ValueError("source completion omitted code-line positions")
        records.completed.add(path)
    elif fields[1] == "error":
        records.completed.add(path)
        records.failures.append(SourceFinding(path, 1, "SOURCE_JULIA_SYNTAX", _decode(fields[2])))
    elif fields[1] == "code":
        lines = tuple(int(value) for value in fields[2].split(",")) if fields[2] else ()
        if (
            path in records.positions
            or tuple(sorted(set(lines))) != lines
            or any(line < 1 for line in lines)
        ):
            raise ValueError("invalid or duplicate source code-line positions")
        records.positions[path] = lines
    else:
        records.spans[path].append(_span(fields))


def _decode(value: str) -> str:
    return base64.b64decode(value, validate=True).decode("utf-8")


def _span(fields: Sequence[str]) -> SourceSpan:
    line, extent, complexity = (int(value) for value in fields[2:5])
    if line < 1 or extent < 1 or complexity < 0:
        raise ValueError("invalid source span extent")
    return SourceSpan(fields[1], _decode(fields[5]), line, extent, complexity)


def _budget_findings(
    path: Path, spans: Sequence[SourceSpan], budgets: SourceBudgets, code_lines: tuple[int, ...]
) -> list[SourceFinding]:
    findings: list[SourceFinding] = []
    count = len(code_lines)
    if count > budgets.source_lines:
        findings.append(
            SourceFinding(
                path,
                code_lines[budgets.source_lines],
                "SOURCE_MODULE_SIZE",
                f"source has {count} code lines; budget is {budgets.source_lines}",
            )
        )
    for span in spans:
        code_count = sum(
            span.line_number <= line < span.line_number + span.line_count for line in code_lines
        )
        limits = (
            (
                ("SOURCE_FUNCTION_SIZE", code_count, budgets.function_lines),
                ("SOURCE_COMPLEXITY", span.complexity, budgets.mccabe),
            )
            if span.kind == "function"
            else (("SOURCE_CLASS_SIZE", code_count, budgets.class_lines),)
        )
        for rule, actual, limit in limits:
            if actual > limit:
                findings.append(
                    SourceFinding(
                        path,
                        span.line_number,
                        rule,
                        f"{span.kind} {span.name!r} has {actual}; budget is {limit}",
                    )
                )
    source = path.read_text(encoding="utf-8")
    _code, commentless, _valid, _interpolation = lex_julia(source)
    return apply_source_exceptions(
        path,
        findings,
        masked_comments(commentless, source),
        ((span.kind, span.line_number) for span in spans),
    )


def audit_julia_file(source_path: Path, budgets: SourceBudgets) -> list[SourceFinding]:
    return list(audit_julia_roots((source_path.parent,), budgets, paths=(source_path,)))


def audit_julia_roots(
    roots: Iterable[Path], budgets: SourceBudgets, *, paths: Sequence[Path] | None = None
) -> tuple[SourceFinding, ...]:
    sources = tuple(paths) if paths is not None else julia_source_paths(roots)
    if not sources:
        return ()
    code_lines: dict[Path, tuple[int, ...]] = {}
    spans, failures = _parsed_spans(sources, code_lines=code_lines)
    findings = [
        *failures,
        *(
            item
            for path in sources
            if path in code_lines
            for item in _budget_findings(path, spans[path], budgets, code_lines[path])
        ),
    ]
    return tuple(
        sorted(findings, key=lambda item: (str(item.path), item.line_number, item.rule_id))
    )


def audit_registered_julia(
    repository_root: Path, components: Sequence[QualityComponent]
) -> RegisteredJuliaAudit:
    selected = julia_quality_components(components)
    findings: set[SourceFinding] = set()
    paths: set[Path] = set()
    for path, budgets in dict.fromkeys(
        (component.path, component.source_budgets) for component in selected
    ):
        sources = julia_source_paths((repository_root / path,))
        paths.update(sources)
        findings.update(audit_julia_roots((), budgets, paths=sources))
    return RegisteredJuliaAudit(
        tuple(component.component_id for component in selected),
        tuple(sorted(paths)),
        tuple(sorted(findings, key=lambda item: (str(item.path), item.line_number, item.rule_id))),
    )
