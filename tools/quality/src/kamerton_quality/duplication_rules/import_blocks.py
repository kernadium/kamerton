"""Import statements carry no logic, so a clone made of them is not reported.

A clone site is an import block when it covers at least one import statement and, with its
import statements and comments set aside, fewer tokens remain than the check's 75-token
minimum, so what is left would not be reported on its own. jscpd can also match comment text.
The remainder is counted generously, never below either scanner's count: each run of
letters, digits and underscores is one token, and so is every other visible character. A
site therefore stays reported whenever 75 tokens of anything other than import statements
were copied, while a clone may still run a few tokens past either end of an import block, as
both scanners do (into the first words of the next declaration, or the closing quotes of a
module docstring).

Import statements, by each language's own syntax; everything else is code:

- Python: ``import`` and ``from ... import`` statements, as the Python parser reads them.
- Mojo: logical ``import`` and ``from ... import`` statements.
- C#: ``using`` directives (namespace, ``static`` and alias forms, optionally ``global``) and
  ``extern alias`` directives. ``using`` statements and declarations are code.
- C++ and HIP: ``#include`` and ``#include_next`` directives and module ``import``
  declarations. ``#pragma once``, include guards and every other directive are code.
- Rust: ``use`` declarations, with or without a visibility, and ``extern crate`` items.
  Attributes on them are code.
- Julia: ``using`` and ``import`` statements, as the Julia parser reads them; the parser runs
  in the duplication filters. ``include`` calls are code.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..csharp.audit import mask_csharp_non_code
from ..csharp.code_lines import csharp_import_ranges
from ..source_audit.mojo_source_spans import mojo_import_ranges
from ..source_audit.source_audit_rust_lexical import mask_rust_non_code, rust_import_ranges
from ..test_contracts.cpp_test_contract import cpp_import_ranges, mask_cpp_non_code
from .duplication_reports import MIN_TOKENS, CloneSite, DuplicationError

Ranges = tuple[tuple[int, int], ...]
# Generous token count: a word, or any other single visible character.
VISIBLE_TOKEN = re.compile(r"\w+|\S")


@dataclass(frozen=True, slots=True)
class ImportLayout:
    """Source text with comments blanked, and its import statements as character ranges."""

    source: str
    code: str
    imports: Ranges
    line_starts: tuple[int, ...]


def line_starts(source: str) -> tuple[int, ...]:
    """Start character offset of every 1-based line in source."""
    return (0, *(match.end() for match in re.finditer("\n", source)))


def line_text(source: str, starts: Sequence[int], line: int) -> str:
    """Exact text of 1-based line, excluding its trailing newline."""
    first = starts[line - 1]
    return source[first : starts[line] - 1] if line < len(starts) else source[first:]


def _blank(source: str, ranges: Sequence[tuple[int, int]]) -> str:
    characters = list(source)
    for first, last in ranges:
        for offset in range(first, last):
            if characters[offset] not in "\r\n":
                characters[offset] = " "
    return "".join(characters)


def _layout(source: str, code: str, imports: Sequence[tuple[int, int]]) -> ImportLayout:
    merged: list[tuple[int, int]] = []
    for first, last in sorted(imports):
        if merged and first <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return ImportLayout(source, code, tuple(merged), line_starts(source))


def _python_comments(source: str, starts: Sequence[int]) -> Ranges:
    try:
        tokens = tuple(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError) as error:
        raise DuplicationError(f"source cannot be tokenized: {error}") from error
    return tuple(
        (starts[token.start[0] - 1] + token.start[1], starts[token.end[0] - 1] + token.end[1])
        for token in tokens
        if token.type == tokenize.COMMENT
    )


def _python_layout(source: str) -> ImportLayout:
    starts = line_starts(source)

    def offset(line: int | None, byte_column: int | None) -> int:
        if line is None or byte_column is None:
            raise DuplicationError("Python import statement has no recorded end")
        text = line_text(source, starts, line).encode("utf-8")[:byte_column]
        return starts[line - 1] + len(text.decode("utf-8", errors="ignore"))

    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise DuplicationError(f"source cannot be parsed: {error}") from error
    imports = tuple(
        (offset(node.lineno, node.col_offset), offset(node.end_lineno, node.end_col_offset))
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    )
    return _layout(source, _blank(source, _python_comments(source, starts)), imports)


def _mojo_layout(source: str) -> ImportLayout:
    starts = line_starts(source)
    imports = mojo_import_ranges(source)
    return _layout(source, _blank(source, _python_comments(source, starts)), imports)


def cpp_code(source: str) -> tuple[str, str]:
    """Comment-blanked code with literals kept, and the fully masked text, offsets preserved."""
    masked = mask_cpp_non_code(source)
    literals = mask_cpp_non_code(source, preserve_comments=True)
    code = "".join(
        " " if hidden != original and literal == original else original
        for original, hidden, literal in zip(source, masked, literals, strict=True)
    )
    return code, masked


def _csharp_code(source: str) -> tuple[str, str]:
    code = mask_csharp_non_code(source, preserve_literals=True, preserve_directives=True)
    return code, mask_csharp_non_code(source)


def _rust_code(source: str) -> tuple[str, str]:
    return mask_rust_non_code(source, preserve_literals=True), mask_rust_non_code(source)


_MASKED_LANGUAGES: dict[
    str, tuple[Callable[[str], tuple[str, str]], re.Pattern[str] | Callable[[str], Ranges]]
] = {
    "cpp": (cpp_code, cpp_import_ranges),
    "cs": (_csharp_code, csharp_import_ranges),
    "rust": (_rust_code, rust_import_ranges),
}


def import_layout(language: str, source: str) -> ImportLayout:
    """The import statements of one source in any scanned language except Julia."""
    if language == "python":
        return _python_layout(source)
    if language == "mojo":
        return _mojo_layout(source)
    if language not in _MASKED_LANGUAGES:
        raise DuplicationError(f"import-block language is unsupported: {language}")
    lexer, pattern = _MASKED_LANGUAGES[language]
    code, masked = lexer(source)
    ranges = (
        tuple(match.span() for match in pattern.finditer(masked))
        if isinstance(pattern, re.Pattern)
        else pattern(source)
    )
    return _layout(source, code, ranges)


def julia_layout(
    source: str, imports: Sequence[tuple[int, int]], comments: Sequence[tuple[int, int]]
) -> ImportLayout:
    """A Julia layout from the Julia parser's one-based, inclusive byte ranges."""
    characters: list[int] = []
    for index, character in enumerate(source):
        characters.extend([index] * len(character.encode("utf-8")))
    characters.append(len(source))

    def span(first: int, last: int) -> tuple[int, int]:
        if not 1 <= first <= last < len(characters):
            raise DuplicationError("Julia parser range escapes its source")
        return characters[first - 1], characters[last]

    code = _blank(source, [span(*row) for row in comments])
    return _layout(source, code, [span(*row) for row in imports])


def site_bounds_offsets(
    source: str, line_starts: Sequence[int], site: CloneSite
) -> tuple[int, int]:
    """Resolve one clone site's start and end character offsets in source."""
    return (
        _line_column_offset(
            source, line_starts, (site.start, site.start_column, site.column_unit), upward=False
        ),
        _line_column_offset(
            source, line_starts, (site.end, site.end_column, site.column_unit), upward=True
        ),
    )


def _line_column_offset(
    source: str,
    starts: Sequence[int],
    position: tuple[int, int, str],
    *,
    upward: bool,
) -> int:
    line, column, unit = position
    if not 1 <= line <= len(starts):
        raise DuplicationError("clone site line escapes its source")
    text = line_text(source, starts, line)
    if unit == "utf8_bytes":
        encoded = text.encode("utf-8")[:column]
        whole = encoded.decode("utf-8", errors="ignore")
        column = len(whole) + int(upward and len(whole.encode("utf-8")) < len(encoded))
    elif unit not in {"ascii", "characters"}:
        raise DuplicationError(f"clone site column unit is unknown: {unit}")
    return starts[line - 1] + min(column, len(text))


def _offset(layout: ImportLayout, line: int, column: int, unit: str, *, upward: bool) -> int:
    return _line_column_offset(
        layout.source, layout.line_starts, (line, column, unit), upward=upward
    )


def has_minimum_code_tokens(layout: ImportLayout, site: CloneSite) -> bool:
    """Count visible tokens in this scanner span; comments are blank, literals remain."""
    first, last = site_bounds_offsets(layout.source, layout.line_starts, site)
    return len(VISIBLE_TOKEN.findall(layout.code, first, last)) >= MIN_TOKENS


def is_import_block(layout: ImportLayout, site: CloneSite) -> bool:
    """Whether the site covers an import statement and too little else to be reported."""
    start = _offset(layout, site.start, site.start_column, site.column_unit, upward=False)
    end = _offset(layout, site.end, site.end_column, site.column_unit, upward=True)
    covered = [
        (max(first, start), min(last, end))
        for first, last in layout.imports
        if first < end and start < last
    ]
    if not any(VISIBLE_TOKEN.search(layout.code, first, last) for first, last in covered):
        return False
    remainder, position = 0, start
    for first, last in covered:
        remainder += len(VISIBLE_TOKEN.findall(layout.code, position, first))
        position = last
    remainder += len(VISIBLE_TOKEN.findall(layout.code, position, end))
    return remainder < MIN_TOKENS
