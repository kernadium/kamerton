"""Existing literal test naming/BDD laws over countable Mojo test declarations."""

import re
from collections.abc import Iterable
from pathlib import Path

from ..source_audit.mojo_source_spans import MojoSpanError, mojo_source_spans
from ..source_audit.source_audit_lexical import section_label_lines

_NAME = re.compile(r"test_should_[a-z0-9_]+_when_[a-z0-9_]+\Z")


def mojo_test_paths(root: Path, active: bool) -> tuple[Path, ...]:
    """The registered family test/support source census, absent before admission."""

    return tuple(sorted((root / "src/mojo/tests").rglob("*.mojo"))) if active else ()


def _body_comment_end(source: str, start_line: int, executable_end: int) -> int:
    """Include trailing body comments without borrowing labels from another suite."""

    lines = source.splitlines()
    definition = lines[start_line - 1]
    indent = len(definition) - len(definition.lstrip())
    end_line = executable_end
    for index in range(executable_end, len(lines)):
        line = lines[index]
        if not line.strip():
            continue
        if len(line) - len(line.lstrip()) <= indent or not line.lstrip().startswith("#"):
            break
        end_line = index + 1
    return end_line


def mojo_test_contract_findings(paths: Iterable[Path]) -> tuple[str, ...]:
    findings: list[str] = []
    count = 0
    for path in sorted(paths):
        source = path.read_text()
        try:
            spans = mojo_source_spans(source)
        except MojoSpanError:
            findings.append(f"{path}:1: TEST_SYNTAX")
            continue
        for span in spans:
            if span.kind != "function" or not span.name.startswith("test_"):
                continue
            count += 1
            if _NAME.fullmatch(span.name) is None:
                findings.append(f"{path}:{span.line_number}: TEST_NAME")
            end_line = _body_comment_end(
                source, span.line_number, span.line_number + span.line_count - 1
            )
            labels = section_label_lines(
                source,
                span.line_number,
                end_line,
            )
            if labels != ("Given", "When", "Then"):
                findings.append(f"{path}:{span.line_number}: TEST_GIVEN_WHEN_THEN")
    if not count:
        findings.append("TEST_EMPTY: no Mojo test function collected")
    return tuple(findings)
