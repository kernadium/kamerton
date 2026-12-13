"""Rust adapter for the existing source-audit checker identities.

Outer ``#[expect]`` attributes are admitted only for the enumerated cast-related Clippy lints plus
``dead_code`` and ``unreachable_pub``, each with a literal alphanumeric reason. Standard Rust lints
(``clippy::allow_attributes``, ``clippy::allow_attributes_without_reason``, and
``unfulfilled_lint_expectations``) in ``src/rust/Cargo.toml`` ``[workspace.lints]`` and the
standalone ``[lints]`` tables (``src/rust/wasm/Cargo.toml``, ``src/rust/ryu-js-ffi/Cargo.toml``)
reject ``#[allow]``, missing reasons, and unused expectations via the compiler itself without
affecting vendored path-patched dependencies.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..gate_registry import QualityComponent, SourceBudgets, active_component_gates
from .source_audit import SourceFinding
from .source_audit_rust_lexical import (
    RustAttribute,
    RustSourceSpan,
    mask_rust_non_code,
    rust_attributes,
    rust_code_line_numbers,
    rust_source_spans,
)
from .source_exceptions import apply_source_exceptions, masked_comments, regular_source_paths

_EXPECT = re.compile(
    r"^\s*#\s*\[\s*expect\s*\(\s*(?P<lint>(?:clippy::)?[a-z0-9_]+)\s*,"
    r"\s*reason\s*=\s*\"(?P<reason>(?:\\.|[^\"\\])+)\"\s*,?\s*\)\s*\]\s*$",
    re.DOTALL,
)
_CFG_SUPPRESSION = re.compile(r"\b(?:allow|expect|used|no_coverage)\s*(?:\(|\b)|\bcoverage\s*\(")
_FORBIDDEN_FLAG = re.compile(
    r"(?<![A-Za-z0-9_-])(?:--cap-lints(?:=[^\s\"',\]]+)?|-A(?:[^\s\"',\]]*)?)"
    r"(?=$|[\s\"',\]])"
)
_UNUSED_EXPECT_LINTS = frozenset({"dead_code", "unreachable_pub"})
_ALLOWED_EXPECT_LINTS = frozenset(
    {
        "clippy::cast_possible_truncation",
        "clippy::cast_precision_loss",
        "clippy::cast_sign_loss",
        *_UNUSED_EXPECT_LINTS,
    }
)


@dataclass(frozen=True, slots=True)
class RustSuppression:
    """One admitted per-item Rust unused-code #[expect(...)] suppression."""

    path: Path
    line_number: int
    lint: str
    reason: str

    def render(self, root: Path) -> str:
        try:
            display = self.path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            display = self.path.as_posix()
        return f"{display}:{self.line_number}: {self.lint}: {self.reason}"


@dataclass(frozen=True, slots=True)
class RegisteredRustAudit:
    component_id: str | None
    source_paths: tuple[Path, ...]
    findings: tuple[SourceFinding, ...]
    suppressions: tuple[RustSuppression, ...] = ()


def _line(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def rust_source_paths(roots: Iterable[Path]) -> tuple[Path, ...]:
    return regular_source_paths(roots, "*.rs")


def _span_finding(
    source_path: Path, span: RustSourceSpan, budgets: SourceBudgets, code_count: int
) -> SourceFinding | None:
    if span.kind == "function" and code_count > budgets.function_lines:
        return SourceFinding(
            source_path,
            span.line_number,
            "SOURCE_FUNCTION_SIZE",
            f"function {span.name!r} has {code_count} code lines; "
            f"budget is {budgets.function_lines}",
        )
    if span.kind == "function" and span.complexity > budgets.mccabe:
        return SourceFinding(
            source_path,
            span.line_number,
            "SOURCE_COMPLEXITY",
            f"function {span.name!r} complexity is {span.complexity}; budget is {budgets.mccabe}",
        )
    if span.kind == "type" and code_count > budgets.class_lines:
        return SourceFinding(
            source_path,
            span.line_number,
            "SOURCE_CLASS_SIZE",
            f"Rust type/trait/impl {span.name!r} has {code_count} code lines; "
            f"budget is {budgets.class_lines}",
        )
    return None


def _budget_findings(
    source_path: Path,
    spans: Sequence[RustSourceSpan],
    budgets: SourceBudgets,
    code_lines: Sequence[int],
) -> list[SourceFinding]:
    findings: list[SourceFinding] = []
    line_count = len(code_lines)
    if line_count > budgets.source_lines:
        findings.append(
            SourceFinding(
                source_path,
                code_lines[budgets.source_lines],
                "SOURCE_MODULE_SIZE",
                f"source has {line_count} code lines; budget is {budgets.source_lines}",
            )
        )
    findings.extend(
        finding
        for span in spans
        if (
            finding := _span_finding(
                source_path,
                span,
                budgets,
                sum(
                    span.line_number <= line < span.line_number + span.line_count
                    for line in code_lines
                ),
            )
        )
        is not None
    )
    return findings


def _admitted_expect_match(attribute_text: str) -> tuple[str, str] | None:
    match = _EXPECT.fullmatch(attribute_text)
    if match is None:
        return None
    lint, reason = match.group("lint"), match.group("reason").strip()
    if lint not in _ALLOWED_EXPECT_LINTS or not any(ch.isalnum() for ch in reason):
        return None
    return lint, reason


def admitted_rust_suppressions(source_path: Path) -> tuple[RustSuppression, ...]:
    """List every admitted dead_code or unreachable_pub #[expect] in one Rust file."""
    source = source_path.read_text(encoding="utf-8")
    records: list[RustSuppression] = []
    for attribute in rust_attributes(source):
        if attribute.name != "expect":
            continue
        parsed = _admitted_expect_match(attribute.text)
        if parsed is not None and parsed[0] in _UNUSED_EXPECT_LINTS:
            records.append(
                RustSuppression(source_path, attribute.line_number, parsed[0], parsed[1])
            )
    return tuple(records)


def rust_admitted_suppressions(paths: Iterable[Path]) -> tuple[RustSuppression, ...]:
    """List every admitted dead_code or unreachable_pub #[expect] across Rust files."""
    return tuple(item for path in paths for item in admitted_rust_suppressions(path))


def _suppression_findings(
    source_path: Path, attributes: Sequence[RustAttribute]
) -> list[SourceFinding]:
    findings: list[SourceFinding] = []
    for attribute in attributes:
        invalid_expect = (
            attribute.name == "expect" and _admitted_expect_match(attribute.text) is None
        )
        cfg_suppression = (
            attribute.name == "cfg_attr" and _CFG_SUPPRESSION.search(attribute.code) is not None
        )
        forbidden = attribute.name in {"allow", "used", "coverage", "no_coverage"}
        if forbidden or cfg_suppression or invalid_expect:
            findings.append(
                SourceFinding(
                    source_path,
                    attribute.line_number,
                    "SOURCE_SUPPRESSION_FORBIDDEN",
                    "Rust allows, coverage-off attributes, conditional suppressions, and "
                    "unapproved expectations are forbidden",
                )
            )
    return findings


def audit_rust_file(source_path: Path, budgets: SourceBudgets) -> list[SourceFinding]:
    source = source_path.read_text(encoding="utf-8")
    masked = mask_rust_non_code(source)
    spans = rust_source_spans(masked)
    attributes = rust_attributes(source, masked=masked)
    code_lines = rust_code_line_numbers(source, masked=masked, attributes=attributes)
    findings = [
        *_budget_findings(source_path, spans, budgets, code_lines),
        *_suppression_findings(source_path, attributes),
    ]
    return apply_source_exceptions(
        source_path,
        findings,
        masked_comments(masked, mask_rust_non_code(source, preserve_comments=True)),
        (("class" if span.kind == "type" else span.kind, span.line_number) for span in spans),
    )


def audit_rust_roots(roots: Iterable[Path], budgets: SourceBudgets) -> tuple[SourceFinding, ...]:
    findings = [
        finding
        for source_path in rust_source_paths(roots)
        for finding in audit_rust_file(source_path, budgets)
    ]
    return tuple(
        sorted(findings, key=lambda item: (str(item.path), item.line_number, item.rule_id))
    )


def _command_suppression_findings(
    repository_root: Path, component: QualityComponent
) -> tuple[SourceFinding, ...]:
    registry_path = repository_root / "spec/quality-gates.json"
    all_gates = active_component_gates(component, pre_push=True)
    gate_findings = [
        SourceFinding(
            registry_path,
            1,
            "SOURCE_SUPPRESSION_FORBIDDEN",
            f"Rust gate {gate_name!r} contains a lint-cap or allow flag",
        )
        for gate_name in sorted(all_gates)
        for command in all_gates[gate_name]
        if any(_FORBIDDEN_FLAG.search(argument) for argument in command)
    ]
    config_paths = {
        path
        for root in (repository_root / ".cargo", repository_root / component.path / ".cargo")
        if root.is_dir()
        for path in root.glob("config*")
        if path.is_file() and not path.is_symlink()
    }
    config_findings = [
        SourceFinding(
            path,
            _line(source, match.start()),
            "SOURCE_SUPPRESSION_FORBIDDEN",
            "Rust configuration contains a lint-cap or allow flag",
        )
        for path in sorted(config_paths)
        for source in (path.read_text(encoding="utf-8"),)
        for match in _FORBIDDEN_FLAG.finditer(source)
    ]
    return (*gate_findings, *config_findings)


def audit_registered_rust(
    repository_root: Path, components: Sequence[QualityComponent]
) -> RegisteredRustAudit:
    component = next(
        (item for item in components if getattr(item, "component_id", None) == "rust_educational"),
        None,
    )
    if component is None:
        return RegisteredRustAudit(None, (), ())
    component_root = repository_root / component.path
    source_paths = rust_source_paths((component_root,))
    findings = (
        *audit_rust_roots((component_root,), component.source_budgets),
        *_command_suppression_findings(repository_root, component),
    )
    return RegisteredRustAudit(
        component.component_id,
        source_paths,
        tuple(sorted(findings, key=lambda item: (str(item.path), item.line_number, item.rule_id))),
        rust_admitted_suppressions(source_paths),
    )


__all__ = [
    "RegisteredRustAudit",
    "RustSuppression",
    "admitted_rust_suppressions",
    "audit_registered_rust",
    "audit_rust_file",
    "audit_rust_roots",
    "rust_admitted_suppressions",
    "rust_source_paths",
]
