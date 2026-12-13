"""Python AST span and cyclomatic-complexity calculations."""

from __future__ import annotations

import ast
import io
import tokenize
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SourceSpan:
    kind: str
    name: str
    line_number: int
    line_count: int
    complexity: int


def python_code_line_numbers(source: str) -> tuple[int, ...]:
    """Count real tokens, excluding imports and actual module/class/function docstrings."""
    tree = ast.parse(source)
    excluded: list[ast.AST] = [
        node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    for owner in ast.walk(tree):
        if not isinstance(owner, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if (
            owner.body
            and isinstance(first := owner.body[0], ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            excluded.append(first)
    rows = source.split("\n")

    def position(line: int, byte_column: int) -> tuple[int, int]:
        return line, len(rows[line - 1].encode("utf-8")[:byte_column].decode("utf-8"))

    ranges = tuple(
        (
            position(node.lineno, node.col_offset),
            position(node.end_lineno, node.end_col_offset),
        )
        for node in excluded
        if isinstance(node, ast.stmt)
        and node.end_lineno is not None
        and node.end_col_offset is not None
    )
    return token_code_line_numbers(source, ranges)


def token_code_line_numbers(
    source: str, excluded: tuple[tuple[tuple[int, int], tuple[int, int]], ...]
) -> tuple[int, ...]:
    """Use tokenizer positions without erasing used multiline string payloads or mixed code."""
    ignored = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
        tokenize.ENCODING,
    }
    lines: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if (
            token.type in ignored
            or token.string == ";"
            or (token.type == tokenize.ERRORTOKEN and not token.string.strip())
        ):
            continue
        if any(start <= token.start and token.end <= end for start, end in excluded):
            continue
        last = token.end[0] - int(token.end[1] == 0)
        lines.update(range(token.start[0], last + 1))
    return tuple(sorted(lines))


def matching_delimiter(source: str, opening: int, left: str, right: str) -> int | None:
    """Return the offset of the ``right`` that closes the ``left`` at ``opening``, if any.

    Nesting counts only these two characters; the caller masks comments and literals.
    """

    depth = 0
    for offset in range(opening, len(source)):
        if source[offset] == left:
            depth += 1
        elif source[offset] == right:
            depth -= 1
            if depth == 0:
                return offset
    return None


def lexical_code_line_numbers(
    source: str,
    excluded: Sequence[tuple[int, int]],
    literals: Sequence[tuple[int, int]],
) -> tuple[int, ...]:
    """Count unexcluded physical code and complete used literals with original positions."""
    characters = list(source)
    for start, end in excluded:
        for offset in range(start, end):
            if characters[offset] not in "\r\n":
                characters[offset] = " "
    starts = (0, *(index + 1 for index, character in enumerate(source) if character == "\n"))
    literal_lines: set[int] = set()
    for start, end in literals:
        if start < end and not any(first <= start and end <= last for first, last in excluded):
            literal_lines.update(
                range(bisect_right(starts, start), bisect_right(starts, end - 1) + 1)
            )
    return tuple(
        line
        for line, text in enumerate("".join(characters).split("\n"), 1)
        if text.strip() or line in literal_lines
    )


class _ComplexityVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.value = 1

    def visit_If(self, syntax_node: ast.If) -> None:
        self.value += 1
        self.generic_visit(syntax_node)

    def visit_For(self, syntax_node: ast.For) -> None:
        self.value += 1
        self.generic_visit(syntax_node)

    def visit_AsyncFor(self, syntax_node: ast.AsyncFor) -> None:
        self.value += 1
        self.generic_visit(syntax_node)

    def visit_While(self, syntax_node: ast.While) -> None:
        self.value += 1
        self.generic_visit(syntax_node)

    def visit_Try(self, syntax_node: ast.Try) -> None:
        self.value += len(syntax_node.handlers)
        self.generic_visit(syntax_node)

    def visit_FunctionDef(self, syntax_node: ast.FunctionDef) -> None:
        del syntax_node

    def visit_AsyncFunctionDef(self, syntax_node: ast.AsyncFunctionDef) -> None:
        del syntax_node

    def visit_ClassDef(self, syntax_node: ast.ClassDef) -> None:
        del syntax_node


def _complexity(syntax_node: ast.AST) -> int:
    visitor = _ComplexityVisitor()
    for child in ast.iter_child_nodes(syntax_node):
        visitor.visit(child)
    return visitor.value


def python_source_spans(source_path: Path) -> tuple[SourceSpan, ...]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    spans: list[SourceSpan] = []
    for syntax_node in ast.walk(tree):
        if isinstance(syntax_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ending_line = syntax_node.end_lineno or syntax_node.lineno
            spans.append(
                SourceSpan(
                    "function",
                    syntax_node.name,
                    syntax_node.lineno,
                    ending_line - syntax_node.lineno + 1,
                    _complexity(syntax_node),
                )
            )
        elif isinstance(syntax_node, ast.ClassDef):
            ending_line = syntax_node.end_lineno or syntax_node.lineno
            spans.append(
                SourceSpan(
                    "class",
                    syntax_node.name,
                    syntax_node.lineno,
                    ending_line - syntax_node.lineno + 1,
                    0,
                )
            )
    return tuple(sorted(spans, key=lambda span: (span.line_number, span.kind, span.name)))


__all__ = [
    "SourceSpan",
    "lexical_code_line_numbers",
    "matching_delimiter",
    "python_code_line_numbers",
    "python_source_spans",
    "token_code_line_numbers",
]
