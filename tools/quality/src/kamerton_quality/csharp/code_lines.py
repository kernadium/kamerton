"""C# code-line accounting: remove lexical comments, never used literal payload lines."""

from __future__ import annotations

import re
from bisect import bisect_right

_LINE_END = re.compile(r"\r\n|[\r\n]")
_RAW_MIN_QUOTES = 3
_NAME = r"@?[A-Za-z_]\w*"
_TYPE = r"[\w.:<>,@\s\[\]()*?]+"
_NAMESPACE = rf"(?:global::)?{_NAME}(?:\s*(?:\.|::)\s*{_NAME})*"
_IMPORT = re.compile(
    rf"\b(?:global\s+)?using\s+(?:(?:unsafe\s+)?{_NAME}\s*=\s*{_TYPE}"
    rf"|static\s+{_TYPE}|{_NAMESPACE})\s*;"
    rf"|\bextern\s+alias\s+{_NAME}\s*;"
)


def csharp_line_starts(source: str) -> tuple[int, ...]:
    """Physical lines use CRLF/LF/CR, not form feeds or embedded Unicode separators."""
    return (0, *(match.end() for match in _LINE_END.finditer(source)))


def csharp_line_number(source: str, offset: int) -> int:
    return bisect_right(csharp_line_starts(source), offset)


def csharp_physical_line_count(source: str) -> int:
    return len(csharp_line_starts(source)) - int(not source or source.endswith(("\r", "\n")))


def _run(source: str, offset: int, character: str) -> int:
    ending = offset
    while ending < len(source) and source[ending] == character:
        ending += 1
    return ending - offset


class _CodeLines:
    def __init__(self, source: str) -> None:
        self.source = source
        self.characters = list(source)
        self.syntax = list(source)
        self.literal_lines: set[int] = set()
        self.line_starts = csharp_line_starts(source)

    def _line_end(self, offset: int) -> int:
        match = _LINE_END.search(self.source, offset)
        return len(self.source) if match is None else match.start()

    def _directive_end(self, offset: int) -> int | None:
        line_start = self.line_starts[bisect_right(self.line_starts, offset) - 1]
        if self.source[offset] != "#" or self.source[line_start:offset].strip():
            return None
        ending = self._line_end(offset)
        comment = self.source.find("//", offset, ending)
        if comment >= 0:
            self._mask_comment(comment, ending)
        return ending

    def _comment_end(self, offset: int) -> int | None:
        if self.source.startswith("//", offset):
            return self._line_end(offset + 2)
        if self.source.startswith("/*", offset):
            ending = self.source.find("*/", offset + 2)
            return len(self.source) if ending < 0 else ending + 2
        return None

    def _mask_comment(self, begin: int, ending: int) -> None:
        for index in range(begin, ending):
            if self.characters[index] not in {"\r", "\n"}:
                self.characters[index] = " "
                self.syntax[index] = " "

    def _mask_syntax(self, begin: int, ending: int) -> None:
        for index in range(begin, ending):
            if self.syntax[index] not in {"\r", "\n"}:
                self.syntax[index] = " "

    def _literal_start(self, offset: int) -> tuple[int, int, int, bool] | None:
        cursor = offset
        dollars = _run(self.source, cursor, "$")
        cursor += dollars
        verbatim = self.source.startswith("@", cursor)
        if verbatim:
            cursor += 1
            if not dollars and self.source.startswith("$", cursor):
                dollars = 1
                cursor += 1
        if cursor >= len(self.source) or self.source[cursor] not in {'"', "'"}:
            return None
        if self.source[cursor] == "'":
            return (cursor, 1, 0, False) if cursor == offset else None
        quotes = _run(self.source, cursor, '"')
        delimiter_width = quotes if quotes >= _RAW_MIN_QUOTES and not verbatim else 1
        return cursor, delimiter_width, dollars, verbatim

    def _mark_literal(self, begin: int, ending: int) -> None:
        if begin < ending:
            first = bisect_right(self.line_starts, begin)
            last = bisect_right(self.line_starts, ending - 1)
            self.literal_lines.update(range(first, last + 1))

    def _interpolation_end(self, offset: int, braces: int) -> int:
        depth = 0
        cursor = offset
        while cursor < len(self.source):
            token = self._token_end(cursor)
            if token is not None:
                cursor = token
            elif self.source[cursor] == "{":
                depth += 1
                cursor += 1
            elif self.source[cursor] == "}":
                if depth == 0 and _run(self.source, cursor, "}") >= braces:
                    return cursor + braces
                depth -= 1
                cursor += 1
            else:
                cursor += 1
        return cursor

    def _raw_end(self, opening: int, quotes: int, dollars: int) -> int:
        cursor = opening + quotes
        segment = opening
        while cursor < len(self.source):
            if self.source[cursor] == '"' and _run(self.source, cursor, '"') >= quotes:
                self._mark_literal(segment, cursor + quotes)
                return cursor + quotes
            if dollars and self.source[cursor] == "{" and _run(self.source, cursor, "{") >= dollars:
                self._mark_literal(segment, cursor)
                # For N+K braces (K<N), the first K are literal and the final N open the hole.
                cursor += _run(self.source, cursor, "{")
                cursor = self._interpolation_end(cursor, dollars)
                segment = cursor
            else:
                cursor += 1
        self._mark_literal(segment, cursor)
        return cursor

    def _quoted_end(self, opening: int, dollars: int, verbatim: bool) -> int:
        quote = self.source[opening]
        cursor = opening + 1
        segment = opening
        while cursor < len(self.source):
            pair = self.source[cursor : cursor + 2]
            if self._escaped_pair(cursor, verbatim):
                cursor += 2
            elif self.source[cursor] == quote:
                self._mark_literal(segment, cursor + 1)
                return cursor + 1
            elif dollars and pair == "{{":
                cursor += 2
            elif dollars and self.source[cursor] == "{":
                self._mark_literal(segment, cursor)
                cursor = self._interpolation_end(cursor + 1, 1)
                segment = cursor
            else:
                cursor += 1
        self._mark_literal(segment, cursor)
        return cursor

    def _escaped_pair(self, cursor: int, verbatim: bool) -> bool:
        return self.source[cursor : cursor + 2] == '""' if verbatim else self.source[cursor] == "\\"

    def _literal_end(self, start: tuple[int, int, int, bool]) -> int:
        opening, quotes, dollars, verbatim = start
        if quotes >= _RAW_MIN_QUOTES:
            return self._raw_end(opening, quotes, dollars)
        return self._quoted_end(opening, dollars, verbatim)

    def _token_end(self, cursor: int) -> int | None:
        directive = self._directive_end(cursor)
        if directive is not None:
            self._mask_syntax(cursor, directive)
            return directive
        comment = self._comment_end(cursor)
        if comment is not None:
            self._mask_comment(cursor, comment)
            return comment
        literal = self._literal_start(cursor)
        if literal is None:
            return None
        ending = self._literal_end(literal)
        self._mask_syntax(cursor, ending)
        return ending

    def imports(self) -> tuple[tuple[int, int], ...]:
        cursor = 0
        while cursor < len(self.source):
            token = self._token_end(cursor)
            cursor = cursor + 1 if token is None else token
        return tuple(match.span() for match in _IMPORT.finditer("".join(self.syntax)))

    def count(self) -> tuple[int, ...]:
        for begin, ending in self.imports():
            self._mask_comment(begin, ending)
        return tuple(
            index
            for index, line in enumerate(_LINE_END.split("".join(self.characters)), 1)
            if line.strip() or index in self.literal_lines
        )


def csharp_code_line_numbers(source: str) -> tuple[int, ...]:
    """Code positions count literal text, not blank/comment-only interpolation code."""
    return _CodeLines(source).count()


def csharp_import_ranges(source: str) -> tuple[tuple[int, int], ...]:
    """Return directive-only imports, never a using statement or resource declaration."""
    return _CodeLines(source).imports()
