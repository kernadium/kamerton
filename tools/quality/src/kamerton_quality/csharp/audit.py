"""Lean lexical C# source and xUnit checks beside compiler/analyzer gates."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..gate_registry import QualityComponent, RegistryError, SourceBudgets
from ..source_audit.source_audit import SourceFinding
from ..source_audit.source_audit_spans import matching_delimiter
from ..source_audit.source_exceptions import (
    apply_source_exceptions,
    masked_comments,
    regular_source_paths,
)
from .code_lines import csharp_code_line_numbers, csharp_line_number, csharp_physical_line_count
from .method_headers import (
    CSharpMethodHeader,
    csharp_method_headers,
    method_body_delimiter,
    unmeasured_method_headers,
)
from .roots import registered_csharp_roots, registered_csharp_test_roots
from .suppressions import (
    CSharpSuppression,
    collect_admitted_suppressions,
    find_admitted_suppressions,
    negative_control_offsets,
)

_NON_CODE = re.compile(
    r"(?P<directive>^[ \t]*\#[^\r\n]*)"
    r'|(?P<raw>\$*(?P<raw_quotes>"{3,})[\s\S]*?(?P=raw_quotes))'
    r'|(?P<verbatim>(?:\$@|@\$|@)"(?:""|[^"])*")'
    r'|(?P<string>\$?"(?:\\[\s\S]|[^"\\])*")'
    r"|(?P<char>'(?:\\[\s\S]|[^'\\])*')"
    r"|(?P<line>//[^\r\n]*)"
    r"|(?P<block>/\*[\s\S]*?\*/)",
    re.MULTILINE,
)
_CLASS = re.compile(
    r"\b(?:class|struct|interface|record(?:\s+(?:class|struct))?)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_BRANCH = re.compile(r"\b(?:if|for|foreach|while|case|catch)\b|&&|\|\||\?(?=[^?;:\r\n]*:)")
_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
# The C# line limit, the same number as max_line_length for *.cs in the root .editorconfig, which
# the formatter reads; a test keeps the two equal.
LINE_CHARACTERS = 120
_LITERAL_GROUPS = frozenset({"raw", "verbatim", "string", "char"})
_URL = re.compile(r"https?://[^\s\"'<>)]+")
# A using directive (plain, static, alias or global) may be longer than the limit: C# allows a break
# there, and the formatter removes it. A using statement or declaration (`using var x = ...;`,
# `using (...)`) is code and keeps the limit: parentheses are allowed only after `Alias =`, where a
# tuple type may stand.
_USING_DIRECTIVE = re.compile(
    r"^[ \t]*(?:global[ \t]+)?using[ \t]+(?:static[ \t]+)?"
    r"(?![ \t]*(?:var|await)\b)"
    r"(?:(?:[A-Za-z_]\w*[ \t]*=[ \t]*[\w.:<>,?\[\]() \t*]+|[\w.:<>,?\[\] \t*]+);|"
    r"(?:[A-Za-z_]\w*[ \t]*=[ \t]*)?[\w.:<>,?\[\] \t*]+<)[ \t]*(?://.*)?$"
)
_SUPPRESSION = re.compile(
    r"^[ \t]*#[ \t]*(?:pragma[ \t]+warning[ \t]+(?:disable|restore[ \t]+CA2201)|"
    r"nullable[ \t]+disable)\b|"
    r"\b(?:Unconditional)?SuppressMessage\s*\(",
    re.IGNORECASE | re.MULTILINE,
)
_COMMENT_SUPPRESSION = re.compile(r"//\s*(?:ReSharper\s+disable|NOSONAR)\b", re.IGNORECASE)
_MSBUILD_SUPPRESSION = re.compile(r"<\s*(?:NoWarn|WarningsNotAsErrors)(?:\s|>)", re.IGNORECASE)
_EDITORCONFIG_SUPPRESSION = re.compile(
    r"^[ \t]*(?:dotnet_diagnostic\.[A-Za-z0-9_]+|dotnet_analyzer_diagnostic"
    r"(?:\.category-[A-Za-z0-9_.-]+)?)\.severity[ \t]*="
    r"[ \t]*(?:none|silent)[ \t]*(?:[;#].*)?$",
    re.IGNORECASE | re.MULTILINE,
)
_ROOT_MSBUILD_CONTROLS = (
    ".editorconfig",
    "Directory.Build.props",
    "Directory.Build.targets",
    "Directory.Packages.props",
)


@dataclass(frozen=True, slots=True)
class CSharpSourceSpan:
    kind: str
    name: str
    start_offset: int
    body_offset: int
    end_offset: int
    line_number: int
    line_count: int
    complexity: int


@dataclass(frozen=True, slots=True)
class RegisteredCSharpAudit:
    component_id: str | None
    production_paths: tuple[Path, ...]
    test_paths: tuple[Path, ...]
    findings: tuple[SourceFinding, ...]
    suppressions: tuple[CSharpSuppression, ...] = ()


def csharp_source_paths(roots: Iterable[Path]) -> tuple[Path, ...]:
    return regular_source_paths(roots, "*.cs")


def mask_csharp_non_code(
    source: str,
    *,
    preserve_comments: bool = False,
    preserve_literals: bool = False,
    preserve_directives: bool = False,
) -> str:
    characters = list(source)
    for match in _NON_CODE.finditer(source):
        if preserve_directives and match.lastgroup == "directive":
            continue
        if preserve_comments and match.lastgroup in {"line", "block", "directive"}:
            continue
        if preserve_literals and match.lastgroup not in {"line", "block", "directive"}:
            continue
        for offset in range(match.start(), match.end()):
            if characters[offset] not in {"\r", "\n"}:
                characters[offset] = " "
    return "".join(characters)


def _switch_expression_arm_count(source: str) -> int:
    arm_offsets: set[int] = set()
    for match in re.finditer(r"\bswitch\s*\{", source):
        opening = match.end() - 1
        closing = matching_delimiter(source, opening, "{", "}")
        if closing is None:
            continue
        segment_start = opening + 1
        nesting: list[str] = []
        for offset in range(opening + 1, closing):
            character = source[offset]
            if character in "([{":
                nesting.append(character)
            elif character in ")]}" and nesting:
                nesting.pop()
            elif not nesting and source.startswith("=>", offset):
                if source[segment_start:offset].strip() != "_":
                    arm_offsets.add(offset)
            elif not nesting and character == ",":
                segment_start = offset + 1
    return len(arm_offsets)


def _method_span_from_offsets(
    source: str,
    start_offset: int,
    name: str,
    opening: int,
) -> CSharpSourceSpan | None:
    closing = matching_delimiter(source, opening, "(", ")")
    if closing is None:
        return None
    located = method_body_delimiter(source, closing)
    if located is None:
        return None
    token, body_offset = located
    end_offset = (
        matching_delimiter(source, body_offset, "{", "}")
        if token == "{"
        else source.find(";", body_offset)
    )
    if end_offset is None or end_offset < 0:
        return None
    line_number = csharp_line_number(source, start_offset)
    ending_line = csharp_line_number(source, end_offset)
    body = source[body_offset + len(token) : end_offset]
    return CSharpSourceSpan(
        "function",
        name,
        start_offset,
        body_offset,
        end_offset,
        line_number,
        ending_line - line_number + 1,
        1 + len(_BRANCH.findall(body)) + _switch_expression_arm_count(body),
    )


def _class_span(source: str, match: re.Match[str]) -> CSharpSourceSpan | None:
    delimiter = re.search(r"[;{]", source[match.end() :])
    if delimiter is None:
        return None
    body_offset = match.end() + delimiter.start()
    end_offset = (
        body_offset
        if delimiter.group() == ";"
        else matching_delimiter(source, body_offset, "{", "}")
    )
    if end_offset is None:
        return None
    line_number = csharp_line_number(source, match.start())
    return CSharpSourceSpan(
        "class",
        match.group("name"),
        match.start(),
        body_offset,
        end_offset,
        line_number,
        csharp_line_number(source, end_offset) - line_number + 1,
        1,
    )


def _append_header_spans(
    masked_source: str,
    headers: Iterable[CSharpMethodHeader],
    spans: list[CSharpSourceSpan],
    method_starts: set[int],
) -> None:
    for header in headers:
        span = _method_span_from_offsets(
            masked_source, header.start_offset, header.name, header.opening_paren
        )
        if span is not None and header.start_offset not in method_starts:
            spans.append(span)
            method_starts.add(header.start_offset)


def csharp_source_spans(masked_source: str) -> tuple[CSharpSourceSpan, ...]:
    spans: list[CSharpSourceSpan] = []
    method_starts: set[int] = set()
    _append_header_spans(masked_source, csharp_method_headers(masked_source), spans, method_starts)
    for match in _CLASS.finditer(masked_source):
        span = _class_span(masked_source, match)
        if span is not None:
            spans.append(span)
    measured_body_offsets = frozenset(span.body_offset for span in spans)
    _append_header_spans(
        masked_source,
        unmeasured_method_headers(masked_source, measured_body_offsets),
        spans,
        method_starts,
    )
    return tuple(sorted(spans, key=lambda span: (span.start_offset, span.kind)))


def _width_findings(source_path: Path, source: str) -> list[SourceFinding]:
    """Lines longer than LINE_CHARACTERS, unless they fit once their string and character literals
    and their URLs are taken out: a line long only because of a literal or a URL is accepted.
    Using directives are exempt."""
    removable = [False] * len(source)
    for match in _NON_CODE.finditer(source):
        if match.lastgroup in _LITERAL_GROUPS:
            removable[match.start() : match.end()] = [True] * (match.end() - match.start())
    for match in _URL.finditer(source):
        removable[match.start() : match.end()] = [True] * (match.end() - match.start())
    findings: list[SourceFinding] = []
    start = 0
    for number, line in enumerate(source.splitlines(keepends=True), start=1):
        text = line.rstrip("\r\n")
        width = len(text)
        if width > LINE_CHARACTERS and not _USING_DIRECTIVE.match(text):
            kept = width - sum(removable[start : start + width])
            if kept > LINE_CHARACTERS:
                findings.append(
                    SourceFinding(
                        source_path,
                        number,
                        "SOURCE_LINE_WIDTH",
                        f"line has {width} characters; the limit is {LINE_CHARACTERS}",
                    )
                )
        start += len(line)
    return findings


def csharp_admitted_suppressions(paths: Iterable[Path]) -> tuple[CSharpSuppression, ...]:
    return collect_admitted_suppressions(paths, mask_csharp_non_code)


def audit_csharp_file(source_path: Path, budgets: SourceBudgets) -> list[SourceFinding]:
    source = source_path.read_text(encoding="utf-8")
    masked = mask_csharp_non_code(source)
    findings = _budget_findings(source_path, source, masked, budgets)
    findings.extend(_width_findings(source_path, source))
    for match in _IDENTIFIER.finditer(masked):
        if len(match.group()) == 1 and match.group().isalpha():
            findings.append(
                SourceFinding(
                    source_path,
                    csharp_line_number(source, match.start()),
                    "SOURCE_SINGLE_CHARACTER_IDENTIFIER",
                    f"single-character identifier {match.group()!r} is forbidden",
                )
            )
    visible_comments = mask_csharp_non_code(source, preserve_comments=True)
    directives = mask_csharp_non_code(source, preserve_directives=True)
    _admitted, admitted_offsets = find_admitted_suppressions(source_path, source, masked)
    permitted = negative_control_offsets(source_path, directives) | admitted_offsets
    matches = (*_SUPPRESSION.finditer(directives), *_COMMENT_SUPPRESSION.finditer(visible_comments))
    findings.extend(
        SourceFinding(
            source_path,
            csharp_line_number(source, match.start()),
            "SOURCE_SUPPRESSION_FORBIDDEN",
            "C# warning and analyzer suppressions are forbidden",
        )
        for match in sorted(matches, key=lambda item: item.start())
        if match.start() not in permitted
    )
    return apply_source_exceptions(
        source_path,
        findings,
        masked_comments(masked, visible_comments),
        ((span.kind, span.line_number) for span in csharp_source_spans(masked)),
    )


def _budget_findings(
    source_path: Path, source: str, masked: str, budgets: SourceBudgets
) -> list[SourceFinding]:
    findings: list[SourceFinding] = []
    code_lines = csharp_code_line_numbers(source)
    line_count = len(code_lines)
    physical_lines = csharp_physical_line_count(source)
    if line_count > budgets.source_lines:
        findings.append(
            SourceFinding(
                source_path,
                code_lines[budgets.source_lines],
                "SOURCE_MODULE_SIZE",
                f"source has {line_count} code lines ({physical_lines} physical); "
                f"budget is {budgets.source_lines}",
            )
        )
    for span in csharp_source_spans(masked):
        span_code_lines = sum(
            span.line_number <= line < span.line_number + span.line_count for line in code_lines
        )
        findings.extend(_span_findings(source_path, span, budgets, span_code_lines))
    return findings


def _span_findings(
    source_path: Path, span: CSharpSourceSpan, budgets: SourceBudgets, code_lines: int
) -> list[SourceFinding]:
    findings: list[SourceFinding] = []
    if span.kind == "function" and code_lines > budgets.function_lines:
        findings.append(
            SourceFinding(
                source_path,
                span.line_number,
                "SOURCE_FUNCTION_SIZE",
                f"function {span.name!r} has {code_lines} code lines ({span.line_count} physical); "
                f"budget is {budgets.function_lines}",
            )
        )
    if span.kind == "function" and span.complexity > budgets.mccabe:
        findings.append(
            SourceFinding(
                source_path,
                span.line_number,
                "SOURCE_COMPLEXITY",
                f"function {span.name!r} complexity is {span.complexity}; "
                f"budget is {budgets.mccabe}",
            )
        )
    if span.kind == "class" and code_lines > budgets.class_lines:
        findings.append(
            SourceFinding(
                source_path,
                span.line_number,
                "SOURCE_CLASS_SIZE",
                f"class {span.name!r} has {code_lines} code lines ({span.line_count} physical); "
                f"budget is {budgets.class_lines}",
            )
        )
    return findings


def audit_csharp_roots(roots: Iterable[Path], budgets: SourceBudgets) -> tuple[SourceFinding, ...]:
    findings: list[SourceFinding] = []
    for source_path in csharp_source_paths(roots):
        findings.extend(audit_csharp_file(source_path, budgets))
    return tuple(
        sorted(findings, key=lambda item: (str(item.path), item.line_number, item.rule_id))
    )


def _control_paths(repository_root: Path, component_path: Path) -> tuple[Path, ...]:
    component_root = repository_root / component_path
    paths = {
        path
        for pattern in ("*.csproj", "*.props", "*.targets", ".editorconfig")
        for path in component_root.rglob(pattern)
        if path.is_file() and not path.is_symlink()
    }
    paths.update(
        path
        for name in _ROOT_MSBUILD_CONTROLS
        if (path := repository_root / name).is_file() and not path.is_symlink()
    )
    return tuple(sorted(paths))


def audit_csharp_controls(repository_root: Path, component_path: Path) -> tuple[SourceFinding, ...]:
    findings: list[SourceFinding] = []
    for path in _control_paths(repository_root, component_path):
        source = path.read_text(encoding="utf-8")
        pattern = (
            _EDITORCONFIG_SUPPRESSION if path.name == ".editorconfig" else _MSBUILD_SUPPRESSION
        )
        findings.extend(
            (
                SourceFinding(
                    path,
                    csharp_line_number(source, match.start()),
                    "SOURCE_SUPPRESSION_FORBIDDEN",
                    "global C# warning and analyzer suppressions are forbidden",
                )
            )
            for match in pattern.finditer(source)
        )
    return tuple(findings)


def audit_registered_csharp(
    repository_root: Path,
    denominator: Mapping[str, object],
    components: Sequence[QualityComponent],
    engine_ids: Sequence[str],
) -> RegisteredCSharpAudit:
    language = denominator.get("csharp_dotnet")
    if language is None and not engine_ids:
        return RegisteredCSharpAudit(None, (), (), ())
    if not isinstance(language, dict):
        raise RegistryError("COV-001 C# denominator must be an object")
    csharp = cast(Mapping[str, object], language)
    activation = csharp.get("activation")
    if not isinstance(activation, dict) or not isinstance(activation.get("engine_id"), str):
        raise RegistryError("COV-001 C# activation engine_id differs")
    engine_id = cast(str, activation["engine_id"])
    if engine_id not in engine_ids:
        return RegisteredCSharpAudit(None, (), (), ())
    component = next((item for item in components if item.component_id == engine_id), None)
    if component is None:
        raise RegistryError(f"registered C# quality component missing: {engine_id}")
    production_roots, test_roots = registered_csharp_roots(repository_root, csharp)
    findings = (
        *audit_csharp_roots((*production_roots, *test_roots), component.source_budgets),
        *audit_csharp_controls(repository_root, component.path),
    )
    production_paths = csharp_source_paths(production_roots)
    test_paths = csharp_source_paths(test_roots)
    return RegisteredCSharpAudit(
        engine_id,
        production_paths,
        test_paths,
        tuple(sorted(findings, key=lambda item: (str(item.path), item.line_number, item.rule_id))),
        csharp_admitted_suppressions(sorted({*production_paths, *test_paths})),
    )


__all__ = [
    "CSharpSourceSpan",
    "CSharpSuppression",
    "RegisteredCSharpAudit",
    "audit_csharp_controls",
    "audit_csharp_file",
    "audit_csharp_roots",
    "audit_registered_csharp",
    "csharp_admitted_suppressions",
    "csharp_source_paths",
    "csharp_source_spans",
    "mask_csharp_non_code",
    "registered_csharp_test_roots",
]
