"""Mojo source budgets and readable identifiers within the existing source gate."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from ..gate_registry import SourceBudgets
from ..manual_core.manual_core_optimizer_device_mojo import _blank_non_code
from .mojo_c_source_audit import audit_mojo_c_file
from .mojo_source_spans import MojoSpanError, mojo_code_line_numbers, mojo_source_spans
from .source_audit import SourceFinding
from .source_exceptions import apply_source_exceptions, hash_comments


def audit_mojo_file(path: Path, budgets: SourceBudgets) -> list[SourceFinding]:
    source = path.read_text(encoding="utf-8")
    findings: list[SourceFinding] = []
    code = _blank_non_code(source)
    for match in re.finditer(r"\b[A-Za-z_]\b", code):
        # These members are the installed max.gpu compiler API, not authored bindings.
        # No blanket exemption for .x (an authored parameter/class still fails).
        borrowed_axis = re.search(
            r"\b(?:block_idx|block_dim|thread_idx|grid_dim)\.$", code[: match.start()]
        ) and match[0] in {"x", "y", "z"}
        if match[0] != "_" and not borrowed_axis:
            findings.append(
                SourceFinding(
                    path,
                    code.count("\n", 0, match.start()) + 1,
                    "SOURCE_SINGLE_CHARACTER_IDENTIFIER",
                    match[0],
                )
            )
    for line, text in enumerate(source.splitlines(), 1):
        if re.search(
            r"#.*(?:noqa|type:\s*ignore|pragma:\s*no\s*(?:cover|branch)|NOSONAR)",
            text,
            re.IGNORECASE,
        ):
            findings.append(
                SourceFinding(
                    path, line, "SOURCE_SUPPRESSION_FORBIDDEN", "Mojo suppression is not admitted"
                )
            )
    try:
        spans = mojo_source_spans(source)
        code_lines = mojo_code_line_numbers(source)
    except MojoSpanError as error:
        findings.append(SourceFinding(path, 1, "SOURCE_MOJO_SYNTAX", str(error)))
        return findings
    if len(code_lines) > budgets.source_lines:
        findings.append(
            SourceFinding(
                path,
                code_lines[budgets.source_lines],
                "SOURCE_MODULE_SIZE",
                f"source has {len(code_lines)} code lines; budget is {budgets.source_lines}",
            )
        )
    for span in spans:
        limit = budgets.function_lines if span.kind == "function" else budgets.class_lines
        count = sum(
            span.line_number <= line < span.line_number + span.line_count for line in code_lines
        )
        if count > limit:
            rule = "SOURCE_FUNCTION_SIZE" if span.kind == "function" else "SOURCE_CLASS_SIZE"
            findings.append(
                SourceFinding(
                    path,
                    span.line_number,
                    rule,
                    f"{span.name} has {count} code lines; budget {limit}",
                )
            )
        if span.kind == "function" and span.complexity > budgets.mccabe:
            findings.append(
                SourceFinding(
                    path,
                    span.line_number,
                    "SOURCE_COMPLEXITY",
                    f"{span.name} complexity {span.complexity}; budget {budgets.mccabe}",
                )
            )
    return apply_source_exceptions(
        path,
        findings,
        hash_comments(source),
        ((span.kind, span.line_number) for span in spans),
    )


def audit_mojo_paths(paths: Iterable[Path], budgets: SourceBudgets) -> tuple[SourceFinding, ...]:
    return tuple(finding for path in sorted(paths) for finding in audit_mojo_file(path, budgets))


def audit_mojo_family(
    root: Path, budgets: SourceBudgets, active: bool
) -> tuple[SourceFinding, ...]:
    """Audit the full registered source family, including native test support."""

    if not active:
        return ()
    family = root / "src/mojo"
    return (
        *audit_mojo_paths(family.rglob("*.mojo"), budgets),
        *(
            finding
            for path in sorted(family.rglob("*"))
            if path.suffix in {".c", ".h"}
            for finding in audit_mojo_c_file(path, budgets)
        ),
    )
