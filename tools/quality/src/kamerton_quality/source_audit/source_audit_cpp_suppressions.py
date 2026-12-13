"""Short C++ suppression checks for NOLINT scopes and reasoned [[maybe_unused]] annotations.

clang-tidy enforces misc-unused-{parameters,using-decls,alias-decls} under WarningsAsErrors: '*';
this module keeps only the compact line-level checks clang-tidy does not enforce: requiring reasons
on [[maybe_unused]] and per-instance NOLINT(misc-unused-*), forbidding NOLINTBEGIN on unused-code
checks, and listing every admitted unused-code suppression.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..test_contracts.cpp_test_contract import mask_cpp_non_code
from .source_audit import SourceFinding

_NOLINT = re.compile(r"\bNOLINT(NEXTLINE|BEGIN|END)?\(([^()]+)\)")
_MAYBE_UNUSED = re.compile(r"\[\[\s*maybe_unused\s*\]\]")
_UNUSED_CHECKS = frozenset(
    {"misc-unused-parameters", "misc-unused-using-decls", "misc-unused-alias-decls"}
)
_SUPPRESSION_TOKEN = re.compile(r"\bNOLINT\w*\b|\bNOSONAR\b|#\s*pragma\s+[^\n]*(?:ignored|disable)")


@dataclass(frozen=True, slots=True)
class CppSuppression:
    """One admitted per-instance C++ unused-code suppression."""

    path: Path
    line_number: int
    kind: str
    reason: str

    def render(self, root: Path) -> str:
        try:
            display = self.path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            display = self.path.as_posix()
        return f"{display}:{self.line_number}: {self.kind}: {self.reason}"


def _has_alnum(text: str) -> bool:
    return any(character.isalnum() for character in text)


def _preceding_comment_reason(lines: list[str], code_lines: list[str], index: int) -> str | None:
    start = index
    while (
        start > 0
        and lines[start - 1].lstrip().startswith("//")
        and not code_lines[start - 1].strip()
        and "NOLINT" not in lines[start - 1]
    ):
        start -= 1
    if start == index:
        return None
    joined = " ".join(line.lstrip().removeprefix("//").strip() for line in lines[start:index])
    return joined if _has_alnum(joined) else None


def _adjacent_reason(
    lines: list[str], code_lines: list[str], index: int, *, after_offset: int | None = None
) -> str | None:
    line = lines[index]
    if after_offset is not None:
        tail = line[after_offset:].strip().lstrip("-:").strip()
        if _has_alnum(tail):
            return tail
    elif "//" in line:
        tail = line.split("//", 1)[1].strip()
        if _has_alnum(tail) and "NOLINT" not in tail:
            return tail
    return _preceding_comment_reason(lines, code_lines, index)


def _native_directive(line: str) -> tuple[str, str, int] | None:
    match = _NOLINT.search(line)
    if match is None or "//" not in line or len(re.findall(r"\bNOLINT\w*\b", line)) != 1:
        return None
    comment_start = line.index("//")
    if match.start() < comment_start:
        return None
    kind = match.group(1) or ""
    checks = match.group(2)
    names = [name.strip() for name in checks.split(",")]
    if "readability-function-size" in names or not all(
        re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)+", name) for name in names
    ):
        return None
    return kind, ",".join(names), match.end()


def _native_owner_metadata(lines: list[str], code_lines: list[str], index: int) -> bool:
    start = index
    while (
        start > 0
        and lines[start - 1].strip()
        and not code_lines[start - 1].strip()
        and "NOLINT" not in lines[start - 1]
    ):
        start -= 1
    metadata = " ".join(
        value.strip().removeprefix("//").strip() for value in lines[start : index + 1]
    )
    owner = re.search(r"\bOwner:\s*([^;]+)", metadata, re.IGNORECASE)
    reason = metadata[: owner.start()].strip() if owner is not None else ""
    return owner is not None and bool(owner[1].strip()) and bool(reason) and "NOLINT" not in reason


def _admit_unused_nolint(
    path: Path,
    lines: list[str],
    code_lines: list[str],
    index: int,
    directive: tuple[str, str, int],
) -> CppSuppression | None:
    kind, checks, match_end = directive
    if kind not in {"", "NEXTLINE"}:
        return None
    has_target = (
        bool(code_lines[index].strip())
        if kind == ""
        else (index + 1 < len(code_lines) and bool(code_lines[index + 1].strip()))
    )
    reason = _adjacent_reason(lines, code_lines, index, after_offset=match_end)
    if not has_target or reason is None:
        return None
    return CppSuppression(path, index + 1, f"NOLINT({checks})", reason)


def _update_native_scope(
    source_lines: tuple[list[str], list[str]],
    index: int,
    directive: tuple[str, str, int],
    active: tuple[int, str] | None,
    admitted: set[int],
) -> tuple[int, str] | None:
    lines, code_lines = source_lines
    kind, checks, _match_end = directive
    if kind == "END":
        if (
            active is not None
            and active[1] == checks
            and any(value.strip() for value in code_lines[active[0] + 1 : index])
        ):
            admitted.update((active[0] + 1, index + 1))
        return None
    if not lines[index].lstrip().startswith("//") or not _native_owner_metadata(
        lines, code_lines, index
    ):
        return active
    if kind == "NEXTLINE" and index + 1 < len(code_lines) and code_lines[index + 1].strip():
        admitted.add(index + 1)
    elif kind == "BEGIN":
        return (index, checks) if active is None else None
    return active


def _scan_nolint_lines(
    path: Path, visible: str, code: str
) -> tuple[frozenset[int], list[CppSuppression]]:
    """Classify valid NOLINT scopes and collect admitted per-instance unused-code NOLINTs."""
    lines, code_lines = visible.splitlines(), code.splitlines()
    admitted: set[int] = set()
    suppressions: list[CppSuppression] = []
    active: tuple[int, str] | None = None
    for index, line in enumerate(lines):
        directive = _native_directive(line)
        if directive is None:
            continue
        names = set(directive[1].split(","))
        if names & _UNUSED_CHECKS:
            if names <= _UNUSED_CHECKS:
                record = _admit_unused_nolint(path, lines, code_lines, index, directive)
                if record is not None:
                    admitted.add(index + 1)
                    suppressions.append(record)
            continue
        active = _update_native_scope((lines, code_lines), index, directive, active, admitted)
    return frozenset(admitted), suppressions


def analyze_cpp_suppressions(
    path: Path, visible: str, code: str
) -> tuple[list[SourceFinding], tuple[CppSuppression, ...]]:
    """Return suppression findings and admitted unused-code suppression records for one C++ file."""
    native_lines, suppressions = _scan_nolint_lines(path, visible, code)
    findings = [
        SourceFinding(
            path,
            visible.count("\n", 0, match.start()) + 1,
            "SOURCE_SUPPRESSION_FORBIDDEN",
            "C++ pragma suppression"
            if match[0].startswith("#")
            else "global or unaccounted C++ suppression",
        )
        for match in _SUPPRESSION_TOKEN.finditer(visible)
        if not (
            match[0].startswith("NOLINT")
            and visible.count("\n", 0, match.start()) + 1 in native_lines
        )
    ]
    lines, code_lines = visible.splitlines(), code.splitlines()
    for match in _MAYBE_UNUSED.finditer(code):
        index = code.count("\n", 0, match.start())
        reason = _adjacent_reason(lines, code_lines, index)
        if reason is None:
            findings.append(
                SourceFinding(
                    path,
                    index + 1,
                    "SOURCE_SUPPRESSION_FORBIDDEN",
                    "C++ [[maybe_unused]] requires an adjacent // reason comment",
                )
            )
        else:
            suppressions.append(CppSuppression(path, index + 1, "[[maybe_unused]]", reason))
    suppressions.sort(key=lambda item: (item.line_number, item.kind))
    return findings, tuple(suppressions)


def cpp_admitted_suppressions(paths: Iterable[Path]) -> tuple[CppSuppression, ...]:
    """List every admitted C++ unused-code suppression across the given paths."""
    records: list[CppSuppression] = []
    for path in paths:
        source = path.read_text(encoding="utf-8")
        _findings, found = analyze_cpp_suppressions(
            path,
            mask_cpp_non_code(source, preserve_comments=True),
            mask_cpp_non_code(source),
        )
        records.extend(found)
    return tuple(records)


__all__ = ["CppSuppression", "analyze_cpp_suppressions", "cpp_admitted_suppressions"]
