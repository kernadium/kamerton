"""Short C# unused-code [SuppressMessage] admission and inventory helpers.

Invalid global and unnecessary suppressions (IDE0076, IDE0077, IDE0079) are enforced by Roslyn
via .editorconfig; this module checks the remaining rule Roslyn does not enforce: admitting
[SuppressMessage] only for per-member IDE0051/IDE0052/IDE0059/IDE0060 with an alphanumeric
Justification and without assembly/module/Scope/Target broadening.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .code_lines import csharp_line_number

_UNUSED_RULE_IDS = frozenset({"IDE0051", "IDE0052", "IDE0059", "IDE0060"})
_SUPPRESS_ATTR = re.compile(
    r"\[[ \t]*(?P<target>[A-Za-z_]\w*[ \t]*:[ \t]*)?"
    r"(?:(?:global::)?System\.Diagnostics\.CodeAnalysis\.)?"
    r"(?P<attr>SuppressMessage(?:Attribute)?)[ \t]*\("
    r"[ \t]*\"(?P<category>[^\"\r\n]*)\"[ \t]*,"
    r"[ \t]*\"(?P<rule>[^\"\r\n]*)\"[ \t]*,"
    r"[ \t]*Justification[ \t]*=[ \t]*\"(?P<justification>[^\"\r\n]*)\"[ \t]*"
    r"\)[ \t]*\]"
)
_NEGATIVE_CONTROL = re.compile(
    r"^[ \t]*#pragma warning disable CA2201[ \t]+//[ \t]*negative control:[ \t]*\S[^\r\n]*\r?\n"
    r"(?P<statement>[^\r\n]+)\r?\n"
    r"(?P<restore>[ \t]*#pragma warning restore CA2201[ \t]*)(?=\r?$)",
    re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class CSharpSuppression:
    """One admitted per-member C# unused-code [SuppressMessage] attribute."""

    path: Path
    line_number: int
    rule_id: str
    category: str
    justification: str

    def render(self, root: Path) -> str:
        try:
            display = self.path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            display = self.path.as_posix()
        return (
            f"{display}:{self.line_number}: {self.rule_id} ({self.category}): {self.justification}"
        )


def _has_alnum(text: str) -> bool:
    return any(character.isalnum() for character in text)


def find_admitted_suppressions(
    source_path: Path, source: str, masked: str
) -> tuple[tuple[CSharpSuppression, ...], set[int]]:
    """Return admitted unused-code [SuppressMessage] records and their SuppressMessage offsets."""
    records: list[CSharpSuppression] = []
    admitted_offsets: set[int] = set()
    for match in _SUPPRESS_ATTR.finditer(source):
        attr_offset = match.start("attr")
        if masked[attr_offset] != source[attr_offset]:
            continue
        if match.group("target") is not None:
            continue
        category = match.group("category").strip()
        raw_rule = match.group("rule").strip()
        rule_id = raw_rule.split(":", 1)[0].strip()
        justification = match.group("justification").strip()
        if (
            rule_id not in _UNUSED_RULE_IDS
            or not _has_alnum(category)
            or not _has_alnum(justification)
        ):
            continue
        admitted_offsets.add(attr_offset)
        records.append(
            CSharpSuppression(
                source_path,
                csharp_line_number(source, match.start()),
                rule_id,
                category,
                justification,
            )
        )
    return tuple(records), admitted_offsets


def _is_negative_control_statement(statement: str) -> bool:
    statement = statement.strip()
    if statement.startswith("throw"):
        return (
            re.fullmatch(
                r"throw[ \t]+new[ \t]+(?:System\.)?OutOfMemoryException[ \t]*\([^;\r\n{}]*\);",
                statement,
            )
            is not None
        )
    if statement.endswith(","):
        constructor = statement[:-1].strip()
        allowed_types: tuple[str | None, ...] = (
            "Exception",
            "SystemException",
            "OutOfMemoryException",
        )
    else:
        declaration = re.fullmatch(
            r"(?:System\.)?OutOfMemoryException[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*=[ \t]*"
            r"(?P<constructor>new[^;\r\n{}]*);",
            statement,
        )
        if declaration is None:
            return False
        constructor = declaration.group("constructor")
        allowed_types = (None, "OutOfMemoryException")
    creation = re.fullmatch(
        r"new(?:[ \t]+(?:System\.)?(?P<exception>Exception|SystemException|OutOfMemoryException))?"
        r"[ \t]*\([ \t]*\)",
        constructor,
    )
    return creation is not None and creation.group("exception") in allowed_types


def negative_control_offsets(source_path: Path, directives: str) -> set[int]:
    if not any(
        part.endswith(".Tests") or part in {"tests", "witnesses"} for part in source_path.parts
    ):
        return set()
    return {
        offset
        for match in _NEGATIVE_CONTROL.finditer(directives)
        if _is_negative_control_statement(match.group("statement"))
        for offset in (match.start(), match.start("restore"))
    }


def collect_admitted_suppressions(
    paths: Iterable[Path], mask_source: Callable[[str], str]
) -> tuple[CSharpSuppression, ...]:
    records: list[CSharpSuppression] = []
    for path in paths:
        source = path.read_text(encoding="utf-8")
        found, _offsets = find_admitted_suppressions(path, source, mask_source(source))
        records.extend(found)
    return tuple(records)


__all__ = [
    "CSharpSuppression",
    "collect_admitted_suppressions",
    "find_admitted_suppressions",
    "negative_control_offsets",
]
