"""Rust adapter for the existing behavior-test contract identities."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..source_audit.source_audit_rust_lexical import (
    RustAttribute,
    RustSourceSpan,
    attributes_before,
    mask_rust_non_code,
    rust_attributes,
    rust_source_spans,
)

_TEST_NAME = re.compile(r"should_[a-z0-9_]+\Z", re.ASCII)
_WHEN_MODULE = re.compile(r"when_[a-z0-9_]+\Z", re.ASCII)
_CASE_ID = re.compile(r"[a-z][a-z0-9_]*\Z", re.ASCII)
_SECTION = re.compile(
    r"^[ \t]*//[ \t]*(Given|When|Then):[ \t]*(?=[^\r\n]*[^\W_]).*$",
    re.MULTILINE,
)
_NUMERIC_LITERAL = re.compile(
    r"(?<![A-Za-z0-9_])(?:0[xob][0-9A-Fa-f_]+|"
    r"(?:\d[\d_]*(?:\.[\d_]*)?|\.[\d_]+)(?:[eE][+-]?[\d_]+)?)"
    r"(?:_[A-Za-z0-9]+|[A-Za-z][A-Za-z0-9]*)?(?![A-Za-z0-9_])"
)
_KEYWORD_LITERAL = re.compile(r"\b(?:false|true)\b")
_TOLERANCE = re.compile(
    r"\b(?:assert_abs_diff_eq|assert_relative_eq|abs_diff_eq|relative_eq)\s*!|"
    r"\.abs\s*\(\s*\)"
)


@dataclass(frozen=True, slots=True)
class _RustTest:
    span: RustSourceSpan
    attributes: tuple[RustAttribute, ...]


@dataclass(frozen=True, slots=True)
class _ParsedRustFile:
    source: str
    masked: str
    spans: tuple[RustSourceSpan, ...]
    attributes: tuple[RustAttribute, ...]
    tests: tuple[_RustTest, ...]


def _tests(
    source: str,
    masked: str,
    spans: Sequence[RustSourceSpan],
    attributes: Sequence[RustAttribute],
) -> tuple[_RustTest, ...]:
    tests: list[_RustTest] = []
    for span in spans:
        if span.kind != "function":
            continue
        preceding = attributes_before(
            source, span.start_offset, masked=masked, attributes=attributes
        )
        if any(attribute.name in {"test", "rstest"} for attribute in preceding):
            tests.append(_RustTest(span, preceding))
    return tuple(tests)


def _parse_rust_file(path: Path) -> _ParsedRustFile:
    source = path.read_text(encoding="utf-8")
    masked = mask_rust_non_code(source)
    spans = rust_source_spans(masked)
    attributes = rust_attributes(source, masked=masked)
    tests = _tests(source, masked, spans, attributes)
    return _ParsedRustFile(source, masked, spans, attributes, tests)


def _section_labels(source: str, test: _RustTest) -> tuple[str, ...]:
    body = source[test.span.start_offset : test.span.end_offset + 1]
    visible_comments = mask_rust_non_code(body, preserve_comments=True)
    return tuple(_SECTION.findall(visible_comments))


def _parameter_ids_are_declared(test: _RustTest) -> bool:
    names = tuple(attribute.name for attribute in test.attributes)
    case_attributes = tuple(name for name in names if name == "case" or name.startswith("case::"))
    if "rstest" not in names:
        return not case_attributes and "values" not in names
    if "values" in names:
        return False
    if not case_attributes:
        return True
    identifiers = tuple(name.removeprefix("case::") for name in case_attributes)
    return (
        all(name.startswith("case::") for name in case_attributes)
        and all(_CASE_ID.fullmatch(identifier) is not None for identifier in identifiers)
        and len(identifiers) == len(set(identifiers))
    )


def _shape(masked: str, test: _RustTest) -> str:
    body = masked[test.span.body_offset + 1 : test.span.end_offset]
    normalized_numbers = _NUMERIC_LITERAL.sub("0", body)
    normalized = _KEYWORD_LITERAL.sub("literal", normalized_numbers)
    return " ".join(normalized.split())


def _test_findings(path: Path, source: str, masked: str, test: _RustTest) -> list[str]:
    findings: list[str] = []
    line = test.span.line_number
    if _TEST_NAME.fullmatch(test.span.name) is None:
        findings.append(f"{path}:{line}: TEST_NAME")
    if _section_labels(source, test) != ("Given", "When", "Then"):
        findings.append(f"{path}:{line}: TEST_GIVEN_WHEN_THEN")
    if not _parameter_ids_are_declared(test):
        findings.append(f"{path}:{line}: TEST_PARAMETER_IDS")
    body = masked[test.span.body_offset + 1 : test.span.end_offset]
    if _TOLERANCE.search(body) is not None:
        findings.append(f"{path}:{line}: TEST_TOLERANCE_REASON")
    return findings


def _external_module_path(path: Path, name: str) -> Path | None:
    module_root = (
        path.parent if path.name in {"lib.rs", "main.rs", "mod.rs"} else path.with_suffix("")
    )
    for candidate in (module_root / f"{name}.rs", module_root / name / "mod.rs"):
        if candidate.is_file() and not candidate.is_symlink():
            return candidate.resolve()
    return None


def _module_findings(
    path: Path,
    parsed: _ParsedRustFile,
    test_bearing_paths: frozenset[Path],
) -> tuple[str, ...]:
    findings: list[str] = []
    for span in parsed.spans:
        if span.kind != "module":
            continue
        attributes = attributes_before(
            parsed.source, span.start_offset, masked=parsed.masked, attributes=parsed.attributes
        )
        is_test_module = any(
            attribute.name == "cfg" and re.search(r"\btest\b", attribute.code) is not None
            for attribute in attributes
        )
        inline_tests = any(
            span.start_offset < test.span.start_offset < span.end_offset for test in parsed.tests
        )
        external_tests = (
            _external_module_path(path, span.name) in test_bearing_paths
            if parsed.masked[span.body_offset] == ";"
            else False
        )
        invalid_name = _WHEN_MODULE.fullmatch(span.name) is None
        if is_test_module and (inline_tests or external_tests) and invalid_name:
            findings.append(f"{path}:{span.line_number}: TEST_NAME")
    return tuple(findings)


def rust_test_paths(paths: Sequence[Path]) -> tuple[Path, ...]:
    sources = {path: _parse_rust_file(path) for path in paths}
    direct_paths = {path.resolve() for path, parsed in sources.items() if parsed.tests}
    selected = {path for path, parsed in sources.items() if parsed.tests}
    for path, parsed in sources.items():
        for span in parsed.spans:
            if span.kind != "module" or parsed.masked[span.body_offset] != ";":
                continue
            attributes = attributes_before(
                parsed.source,
                span.start_offset,
                masked=parsed.masked,
                attributes=parsed.attributes,
            )
            is_test_module = any(
                attribute.name == "cfg" and re.search(r"\btest\b", attribute.code) is not None
                for attribute in attributes
            )
            if is_test_module and _external_module_path(path, span.name) in direct_paths:
                selected.add(path)
    return tuple(sorted(selected))


def rust_test_contract_findings(test_paths: Sequence[Path]) -> tuple[str, ...]:
    findings: list[str] = []
    test_count = 0
    sources = {path: _parse_rust_file(path) for path in test_paths}
    test_bearing_paths = frozenset(
        path.resolve() for path, parsed in sources.items() if parsed.tests
    )
    for path, parsed in sources.items():
        test_count += len(parsed.tests)
        findings.extend(_module_findings(path, parsed, test_bearing_paths))
        shapes: dict[str, int] = {}
        for test in parsed.tests:
            findings.extend(_test_findings(path, parsed.source, parsed.masked, test))
            shape = _shape(parsed.masked, test)
            if shape in shapes:
                findings.append(f"{path}:{test.span.line_number}: TEST_DUPLICATION")
            shapes[shape] = test.span.line_number
    if test_count == 0:
        findings.append("TEST_EMPTY: no Rust test function executed")
    return tuple(findings)


__all__ = ["rust_test_contract_findings", "rust_test_paths"]
