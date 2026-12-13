"""Mojo indentation/bracket span parser, not a compiler or numerical analyzer."""

from __future__ import annotations

import io
import re
import tokenize
from dataclasses import dataclass

from ..manual_core.manual_core_optimizer_device_mojo import _blank_non_code
from .source_audit_spans import SourceSpan, token_code_line_numbers

_DECLARATION = re.compile(r"(?:def|fn|struct|trait)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_BRANCH = re.compile(r"(?:comptime\s+)?(?:if|elif|for|while|except)\b")
_IMPORT = frozenset({"from", "import"})


class MojoSpanError(ValueError):
    """The source cannot be counted without guessing a structural boundary."""


@dataclass(frozen=True, slots=True)
class MojoStatement:
    line: int
    end_line: int
    indent: int
    text: str


def _statement_tokens(source: str) -> tuple[tuple[tokenize.TokenInfo, ...], ...]:
    """Keep literal statements while separating complete logical imports from trailing code."""
    _validated_code(source)
    statements: list[tuple[tokenize.TokenInfo, ...]] = []
    current: list[tokenize.TokenInfo] = []
    depth = 0
    ignored = {tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in ignored or (
            token.type == tokenize.ERRORTOKEN and not token.string.strip()
        ):
            continue
        if token.type == tokenize.NEWLINE or (token.string == ";" and depth == 0):
            if current:
                statements.append(tuple(current))
                current = []
        else:
            current.append(token)
            if token.type == tokenize.OP:
                depth += int(token.string in "([{") - int(token.string in ")]}")
    if current:
        statements.append(tuple(current))
    return tuple(statements)


def mojo_import_ranges(source: str) -> tuple[tuple[int, int], ...]:
    """Select complete logical imports, including bracket/backslash continuations."""
    starts = (0, *(index + 1 for index, character in enumerate(source) if character == "\n"))
    return tuple(
        (
            starts[statement[0].start[0] - 1] + statement[0].start[1],
            starts[statement[-1].end[0] - 1] + statement[-1].end[1],
        )
        for statement in _statement_tokens(source)
        if statement[0].string in _IMPORT
    )


def mojo_code_line_numbers(source: str) -> tuple[int, ...]:
    """Ignore imports and first-string suite documentation, never assigned/executable strings."""
    excluded: list[tuple[tuple[int, int], tuple[int, int]]] = []
    previous: tuple[tokenize.TokenInfo, ...] = ()
    for statement in _statement_tokens(source):
        documented_suite = not previous or (
            previous[0].string in {"def", "fn", "struct", "trait"}
            and previous[-1].string == ":"
            and statement[0].start[1] > previous[0].start[1]
        )
        docstring = documented_suite and all(token.type == tokenize.STRING for token in statement)
        if statement[0].string in _IMPORT or docstring:
            excluded.append((statement[0].start, statement[-1].end))
        previous = statement
    return token_code_line_numbers(source, tuple(excluded))


def _validated_code(source: str) -> str:
    # The compiler owns semantic syntax. This parser must nevertheless reject
    # ambiguous strings/brackets/indentation instead of issuing zero spans.
    try:
        tokens = tuple(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError) as error:
        raise MojoSpanError(str(error)) from error
    if any(token.type == tokenize.ERRORTOKEN and token.string in {'"', "'"} for token in tokens):
        raise MojoSpanError("unterminated literal")
    return _blank_non_code(source)


def _balance_line(text: str, stack: list[str], line: int) -> None:
    pairs = {")": "(", "]": "[", "}": "{"}
    for character in text:
        if character in "([{":
            stack.append(character)
        elif character in ")]}" and (not stack or stack.pop() != pairs[character]):
            raise MojoSpanError(f"line {line}: unbalanced delimiter")


def mojo_statements(source: str) -> tuple[MojoStatement, ...]:
    """Join logical lines without treating literal/comment tokens as syntax."""

    code = _validated_code(source)
    rows: list[MojoStatement] = []
    stack: list[str] = []
    pieces: list[str] = []
    start = indent = 0
    for line, text in enumerate(code.splitlines(), 1):
        if "\t" in text[: len(text) - len(text.lstrip())]:
            raise MojoSpanError(f"line {line}: tab indentation is unsupported")
        stripped = text.strip()
        if not stripped:
            continue
        if not pieces:
            start = line
            indent = len(text) - len(text.lstrip())
        pieces.append(stripped.removesuffix("\\"))
        _balance_line(text, stack, line)
        if not stack and not stripped.endswith("\\"):
            rows.append(MojoStatement(start, line, indent, " ".join(pieces)))
            pieces = []
    if stack or pieces:
        raise MojoSpanError("unterminated logical statement")
    return tuple(rows)


def mojo_source_spans(source: str) -> tuple[SourceSpan, ...]:
    """Count physical declaration spans and Python-equivalent branch nodes.

    As in the existing Python adapter, if/elif, for, while and exception
    handlers count; boolean operators do not add a separate branch. Nested
    function/type bodies are excluded from their enclosing function count.
    """

    rows = mojo_statements(source)
    declarations: list[tuple[int, int, str, str]] = []
    for index, row in enumerate(rows):
        declaration = _DECLARATION.match(row.text)
        if declaration is None:
            if re.match(r"(?:def|fn|struct|trait)\b", row.text):
                raise MojoSpanError(f"line {row.line}: unsupported declaration")
            continue
        if not row.text.endswith(":"):
            raise MojoSpanError(f"line {row.line}: declaration lacks suite")
        ending = index + 1
        while ending < len(rows) and rows[ending].indent > row.indent:
            ending += 1
        if ending == index + 1:
            raise MojoSpanError(f"line {row.line}: declaration body is missing")
        kind = "function" if row.text.startswith(("def ", "fn ")) else "class"
        declarations.append((index, ending, kind, declaration[1]))
    spans: list[SourceSpan] = []
    for start, ending, kind, name in declarations:
        excluded = {
            index
            for nested, stop, _, _ in declarations
            if start < nested < ending
            for index in range(nested, stop)
        }
        complexity = 1 + sum(
            bool(_BRANCH.match(rows[index].text))
            for index in range(start + 1, ending)
            if index not in excluded
        )
        spans.append(
            SourceSpan(
                kind,
                name,
                rows[start].line,
                rows[ending - 1].end_line - rows[start].line + 1,
                complexity if kind == "function" else 0,
            )
        )
    return tuple(spans)
