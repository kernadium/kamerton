"""Bounded C lexical spans for the existing Mojo transport source budgets."""

from __future__ import annotations

import re
from pathlib import Path

from ..csharp.audit import mask_csharp_non_code
from ..gate_registry import SourceBudgets
from ..test_contracts.cpp_test_contract import cpp_code_line_numbers
from .source_audit import SourceFinding
from .source_exceptions import apply_source_exceptions, masked_comments

_FUNCTION = re.compile(
    r"(?m)^[ \t]*(?:(?:extern|static|const|unsigned|signed|struct|enum)\s+)*"
    r"[A-Za-z_]\w*[ \t*]+(?P<name>[A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{"
)
_BRANCH = re.compile(r"\b(?:if|for|while|case)\b|&&|\|\||\?")
_RECORD = re.compile(r"(?m)^[ \t]*(?:typedef\s+)?(?:struct|union)\s+(?:[A-Za-z_]\w*\s*)?\{")
_DECLARATION = re.compile(
    r"(?m)^[ \t]*(?:extern\s+)?[A-Za-z_]\w*[ \t*]+[A-Za-z_]\w*\s*"
    r"\([^;{}]*\)[^;{}]*;"
)


def _body_end(code: str, opening: int) -> int | None:
    depth = 1
    ending = opening + 1
    while ending < len(code) and depth:
        depth += (code[ending] == "{") - (code[ending] == "}")
        ending += 1
    return None if depth else ending


def _record_findings(
    path: Path, code: str, budgets: SourceBudgets, code_lines: tuple[int, ...]
) -> tuple[list[SourceFinding], int]:
    matches = tuple(_RECORD.finditer(code))
    findings: list[SourceFinding] = []
    for match in matches:
        line = code.count("\n", 0, match.start()) + 1
        ending = _body_end(code, match.end() - 1)
        if ending is None:
            findings.append(SourceFinding(path, line, "SOURCE_C_SYNTAX", "unclosed C record"))
            continue
        alias = re.match(r"\s*(?:[A-Za-z_]\w*\s*)?;", code[ending:])
        if alias is None:
            findings.append(SourceFinding(path, line, "SOURCE_C_SYNTAX", "unterminated C record"))
            continue
        last = code.count("\n", 0, ending + alias.end() - 1) + 1
        count = sum(line <= number <= last for number in code_lines)
        if count > budgets.class_lines:
            findings.append(
                SourceFinding(
                    path,
                    line,
                    "SOURCE_CLASS_SIZE",
                    f"C record: {count} exceeds {budgets.class_lines}",
                )
            )
    return findings, len(matches)


def audit_mojo_c_file(path: Path, budgets: SourceBudgets) -> list[SourceFinding]:
    source = path.read_text()
    code = mask_csharp_non_code(source)
    code_lines = cpp_code_line_numbers(source)
    findings: list[SourceFinding] = []
    if len(code_lines) > budgets.source_lines:
        findings.append(
            SourceFinding(
                path,
                code_lines[budgets.source_lines],
                "SOURCE_MODULE_SIZE",
                f"C transport has {len(code_lines)} code lines; budget is {budgets.source_lines}",
            )
        )
    if re.search(r"\b(?:NOLINT|NOSONAR)\b|#\s*pragma\s+.*(?:ignored|disable)", source):
        findings.append(
            SourceFinding(path, 1, "SOURCE_SUPPRESSION_FORBIDDEN", "C suppression is not admitted")
        )
    matches = tuple(_FUNCTION.finditer(code))
    records, record_count = _record_findings(path, code, budgets, code_lines)
    findings.extend(records)
    header_declarations = path.suffix == ".h" and (
        record_count > 0 or _DECLARATION.search(code) is not None
    )
    if not matches and not header_declarations:
        return [
            *findings,
            SourceFinding(path, 1, "SOURCE_C_SYNTAX", "no countable C definition/declaration"),
        ]
    for match in matches:
        opening = match.end() - 1
        ending = _body_end(code, opening)
        line = code.count("\n", 0, match.start()) + 1
        if ending is None:
            findings.append(SourceFinding(path, line, "SOURCE_C_SYNTAX", "unclosed C body"))
            continue
        last = code.count("\n", 0, ending - 1) + 1
        count = sum(line <= number <= last for number in code_lines)
        complexity = 1 + len(_BRANCH.findall(code[opening:ending]))
        for rule, observed, limit in (
            ("SOURCE_FUNCTION_SIZE", count, budgets.function_lines),
            ("SOURCE_COMPLEXITY", complexity, budgets.mccabe),
        ):
            if observed > limit:
                findings.append(
                    SourceFinding(path, line, rule, f"{match['name']}: {observed} exceeds {limit}")
                )
    findings.extend(
        SourceFinding(
            path,
            code.count("\n", 0, match.start()) + 1,
            "SOURCE_SINGLE_CHARACTER_IDENTIFIER",
            match[0],
        )
        for match in re.finditer(r"(?<!\.)\b[A-Za-z]\b", code)
    )
    return apply_source_exceptions(
        path,
        findings,
        masked_comments(code, mask_csharp_non_code(source, preserve_comments=True)),
        (
            (kind, code.count("\n", 0, match.start()) + 1)
            for kind, pattern in (("class", _RECORD), ("function", _FUNCTION))
            for match in pattern.finditer(code)
        ),
    )
