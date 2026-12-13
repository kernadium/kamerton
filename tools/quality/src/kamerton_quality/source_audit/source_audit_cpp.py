"""C++ code-line file, function and record ceilings; clang-tidy keeps control-statement counts.

A function counts the code lines after the line holding its body's opening brace (or ``try``)
through its closing brace, excluding blank, comment and include lines. Function size applies
to production sources; doctest sources keep the file and record ceilings.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..gate_registry import QualityComponent, RegistryError, SourceBudgets
from ..source_ownership.source_ownership_roots import (
    CPP_PRODUCTION_ROOTS,
    CPP_SOURCE_SUFFIXES,
    CPP_TEST_ROOTS,
    HARDWARE_LIMITS_COMPONENT_ID,
    hardware_limits_source_paths,
)
from ..test_contracts.cpp_test_contract import (
    cpp_code_line_numbers,
    cpp_test_paths,
    mask_cpp_non_code,
)
from .source_audit import SourceFinding
from .source_audit_cpp_scopes import CPP_RECORD_SCOPES, cpp_scope_header
from .source_audit_cpp_suppressions import (
    CppSuppression,
    analyze_cpp_suppressions,
    cpp_admitted_suppressions,
)
from .source_exceptions import apply_source_exceptions, masked_comments

_RECORD = re.compile(
    r"\b(?:class|struct|union)\s+(?:\[\[.*?\]\]\s*)?"
    r"(?:[A-Za-z_]\w*\s*)?(?:final\s*)?(?::[^;{}]+)?\{"
)
CONTROL_PATHS = (
    "src/cpp/test/source_budget_control.cpp",
    "src/cpp/test/control_statement_violation.cpp",
)
_TOKEN = re.compile(r"[A-Za-z_]\w*|\d[\w.']*|::|->|\.\.\.|&&|\S")
_NAME = re.compile(r"[A-Za-z_]\w*\Z")
_CLOSERS = {"(": ")", "[": "]", "{": "}"}
# Keywords taking a parenthesized operand; none of them names a defined function.
_NOT_NAMES = frozenset(
    {"__attribute__", "__declspec", "alignas", "alignof", "decltype", "noexcept"}
    | {"requires", "sizeof", "static_assert", "throw"}
)
# Specifiers that may follow a parameter list before its body, and the bracketed groups
# that noexcept, throw, __attribute__ and attributes carry.
_TAIL_WORDS = frozenset(
    {"&", "&&", "const", "final", "mutable", "override", "volatile"}
    | {"(", "[", "__attribute__", "noexcept", "throw"}
)
_SCOPE_KEYS = frozenset({"TEST_SUITE", "DOCTEST_TEST_SUITE"})
_OPERATOR_SYMBOL_TOKENS = 3  # The longest operator names, "new [ ]" and "< = >", have three.
_Token = tuple[str, int]


@dataclass(frozen=True, slots=True)
class CppFunctionSpan:
    """A function definition's name line, body lines and character offsets."""

    name: str
    line_number: int
    body_line: int
    end_line: int
    body_start: int
    body_end: int


def _group_end(tokens: Sequence[_Token], opening: int) -> int | None:
    """The token closing ``tokens[opening]``, counting only that bracket kind."""
    left = tokens[opening][0]
    right = _CLOSERS[left]
    depth = 0
    for index in range(opening, len(tokens)):
        depth += (tokens[index][0] == left) - (tokens[index][0] == right)
        if depth == 0:
            return index
    return None


def _angle_end(tokens: Sequence[_Token], opening: int) -> int | None:
    """The '>' closing a template argument list, skipping bracketed groups inside it."""
    depth = 0
    index = opening
    while index < len(tokens):
        text = tokens[index][0]
        closing = _group_end(tokens, index) if text in _CLOSERS else index
        if closing is None:
            return None
        depth += (text == "<") - (text == ">")
        if depth == 0:
            return index
        index = closing + 1
    return None


def _declaration_start(head: Sequence[_Token]) -> int:
    """Skip leading attributes, template headers and 'export'/'typedef' before a declaration."""
    index = 0
    while index < len(head):
        text = head[index][0]
        following = head[index + 1][0] if index + 1 < len(head) else ""
        if text == "template" and following == "<":
            closing = _angle_end(head, index + 1)
        elif text == "[":
            closing = _group_end(head, index)
        elif text in {"export", "typedef"}:
            closing = index
        else:
            return index
        if closing is None:
            return index
        index = closing + 1
    return index


def _template_name(head: Sequence[_Token], closing: int, start: int) -> int:
    """The token before the '<' that matches a template-id's closing '>'."""
    depth = 0
    for index in range(closing, start - 1, -1):
        depth += (head[index][0] == ">") - (head[index][0] == "<")
        if depth == 0:
            return index - 1
    return start - 1


def _name_before(head: Sequence[_Token], opening: int, start: int) -> int | None:
    """The declarator name ending at a parameter list: identifier, template-id or operator."""
    nearest = max(start, opening - _OPERATOR_SYMBOL_TOKENS - 1)
    for index in range(opening - 1, nearest - 1, -1):
        if head[index][0] == "operator":
            return index
    previous = opening - 1
    if previous >= start and head[previous][0] == ">":
        previous = _template_name(head, previous, start)
    text = head[previous][0] if previous >= start else ""
    return previous if _NAME.match(text) and text not in _NOT_NAMES else None


def _qualified_name_end(head: Sequence[_Token], index: int) -> int:
    """The end of a possibly qualified or templated member or base-class name."""
    while index < len(head):
        text = head[index][0]
        if text == "<":
            closing = _angle_end(head, index)
            if closing is None:
                return index
            index = closing + 1
        elif _NAME.match(text) or text == "::":
            index += 1
        else:
            return index
    return index


def _initializer_kind(head: Sequence[_Token], index: int) -> str | None:
    """Walk a constructor's 'member(value), base{value}' list from after its colon.

    A trailing name means the brace being classified initializes that member; a complete
    trailing initializer means the brace opens the constructor body.
    """
    while True:
        name_end = _qualified_name_end(head, index)
        if name_end in {index, len(head)}:
            return "initializer" if index < name_end else None
        closing = _group_end(head, name_end) if head[name_end][0] in {"(", "{"} else None
        if closing is None:
            return None
        index = closing + 1
        if index < len(head) and head[index][0] == "...":
            index += 1
        if index == len(head) or head[index][0] != ",":
            return "function" if index == len(head) else None
        index += 1


def _try_kind(head: Sequence[_Token], index: int) -> str | None:
    """A function-try-block: 'try', then an optional constructor initializer list."""
    if index == len(head):
        return "try"
    kind = _initializer_kind(head, index + 1) if head[index][0] == ":" else None
    return "try" if kind == "function" else kind


def _constraint_kind(head: Sequence[_Token], index: int) -> str | None:
    """Walk a trailing requires-clause up to the brace being classified.

    A nested requires-expression owns the next brace group: a brace arriving while one still
    awaits its requirements belongs to the constraint, not to the function body.
    """
    pending = False
    while index < len(head):
        text = head[index][0]
        if text in {":", "try"} and not pending:
            return _CLAUSES[text](head, index + 1)
        closing = _group_end(head, index) if text in _CLOSERS else index
        if closing is None:
            return None
        pending = text == "requires" or (pending and text == "(")
        index = closing + 1
    return "constraint" if pending else "function"


def _tail_kind(head: Sequence[_Token], index: int) -> str | None:
    """Classify what follows a parameter list: specifiers, a trailing type, then a clause."""
    trailing = False
    while index < len(head):
        text = head[index][0]
        # Only a constructor, which has no trailing return type, takes an initializer list; a
        # trailing type may hold a top-level ':' in a conditional template argument.
        clause = None if trailing and text == ":" else _CLAUSES.get(text)
        if clause is not None:
            return clause(head, index + 1)
        trailing = trailing or text == "->"
        closing = _group_end(head, index) if text in _CLOSERS else index
        if closing is None or not (trailing or text in _TAIL_WORDS):
            return None
        index = closing + 1
    return "function"


# What may end a declarator before its body: a requires-clause, a function-try-block or a
# constructor initializer list.
_CLAUSES = {":": _initializer_kind, "requires": _constraint_kind, "try": _try_kind}


def _function_kind(head: Sequence[_Token], start: int) -> tuple[str, int | None]:
    """Find the parameter list whose following tokens lead to a body or initializer brace."""
    index = start
    while index < len(head):
        text = head[index][0]
        closing = _group_end(head, index) if text in _CLOSERS else index
        if closing is None:
            return "other", None
        name = _name_before(head, index, start) if text == "(" else None
        kind = None if name is None else _tail_kind(head, closing + 1)
        if kind is not None:
            return kind, name
        index = closing + 1
    return "other", None


def _head_kind(head: Sequence[_Token], head_text: str) -> tuple[str, int | None]:
    """Classify the declaration before a brace: a scope, function body, initializer or other."""
    scope = cpp_scope_header(head_text)
    if scope is not None:
        return ("other", None) if scope[0] == "enum" else ("scope", None)
    start = _declaration_start(head)
    words = tuple(text for text, _offset in head[start:])
    first = words[0] if words else ""
    if "namespace" in words or words == ("extern",) or first in _SCOPE_KEYS:
        return "scope", None
    kind, name = _function_kind(head, start)
    if kind == "other" and first in CPP_RECORD_SCOPES:
        return "scope", None
    return kind, name


class _FunctionScanner:
    """Walk namespace and record scopes; bodies, initializers and enumerations stay opaque."""

    def __init__(self, code: str) -> None:
        masked = mask_cpp_non_code(code, mask_directives=True)
        self.masked = masked
        self.tokens = tuple((match.group(), match.start()) for match in _TOKEN.finditer(masked))
        self.starts = (0, *(index + 1 for index, text in enumerate(masked) if text == "\n"))
        self.spans: list[CppFunctionSpan] = []
        self.unclosed: list[int] = []
        self.head = 0

    def line(self, offset: int) -> int:
        return bisect_right(self.starts, offset)

    def scan(self) -> None:
        index = 0
        while index < len(self.tokens):
            index = self._step(index) + 1

    def _step(self, index: int) -> int:
        text = self.tokens[index][0]
        if text == "{":
            return self._brace(index)
        if text in {"(", "["}:
            return self._skip(index)
        if text in {";", "}"} or self._label(index):
            self.head = index + 1
        return index

    def _label(self, index: int) -> bool:
        """An access specifier ends the member declaration before it."""
        return (
            self.tokens[index][0] == ":"
            and index == self.head + 1
            and self.tokens[self.head][0] in {"public", "private", "protected"}
        )

    def _skip(self, index: int) -> int:
        """Skip a bracketed group; an unclosed one hides every later extent, so it is recorded."""
        closing = _group_end(self.tokens, index)
        if closing is None:
            self.unclosed.append(self.tokens[index][1])
            return len(self.tokens)
        return closing

    def _brace(self, index: int) -> int:
        head = self.tokens[self.head : index]
        head_text = self.masked[head[0][1] : self.tokens[index][1]] if head else ""
        kind, name = _head_kind(head, head_text)
        if kind == "scope":
            self.head = index + 1
            return index
        closing = self._skip(index)
        if kind in {"function", "try"} and name is not None and closing < len(self.tokens):
            opening = self.tokens[index]
            if kind == "try":  # A function-try-block opens at the 'try' found after its name.
                closing = self._handlers(closing)
                opening = next(token for token in head[name:] if token[0] == "try")
            end_token = self.tokens[closing]
            self.spans.append(
                CppFunctionSpan(
                    head[name][0],
                    self.line(head[name][1]),
                    self.line(opening[1]),
                    self.line(end_token[1]),
                    opening[1],
                    end_token[1] + len(end_token[0]),
                )
            )
            self.head = closing + 1
        return closing

    def _handlers(self, closing: int) -> int:
        """A function-try-block's body ends with its last 'catch (...) {...}' handler."""
        tokens = self.tokens
        while [text for text, _offset in tokens[closing + 1 : closing + 3]] == ["catch", "("]:
            parameters = _group_end(tokens, closing + 2)
            body = len(tokens) if parameters is None else parameters + 1
            if body >= len(tokens) or tokens[body][0] != "{":
                return closing
            ending = _group_end(tokens, body)
            if ending is None:
                return closing
            closing = ending
        return closing


def cpp_function_spans(code: str) -> tuple[tuple[CppFunctionSpan, ...], tuple[int, ...]]:
    """Function definitions in C++ source, plus the lines opening a group that never closes.

    Lambdas and local classes belong to their enclosing body; namespace-scope lambdas are
    initializers, not definitions. Unclosed records stay with the record check.
    """
    scanner = _FunctionScanner(code)
    scanner.scan()
    return tuple(scanner.spans), tuple(scanner.line(offset) for offset in scanner.unclosed)


def _declarations(code: str, spans: Sequence[CppFunctionSpan]) -> tuple[tuple[str, int], ...]:
    return (
        *(("class", code.count("\n", 0, match.start()) + 1) for match in _RECORD.finditer(code)),
        *(("function", span.line_number) for span in spans),
    )


def cpp_declarations(code: str) -> tuple[tuple[str, int], ...]:
    """Record and function-name lines that a local exception marker may precede."""
    spans, _unclosed = cpp_function_spans(code)
    return _declarations(code, spans)


def _function_findings(
    path: Path, spans: Sequence[CppFunctionSpan], code_lines: Sequence[int], limit: int
) -> list[SourceFinding]:
    findings: list[SourceFinding] = []
    for span in spans:
        count = bisect_right(code_lines, span.end_line) - bisect_right(code_lines, span.body_line)
        if count > limit:
            findings.append(
                SourceFinding(
                    path,
                    span.line_number,
                    "SOURCE_FUNCTION_SIZE",
                    f"function {span.name!r} has {count} code lines; budget is {limit}",
                )
            )
    return findings


def _record_findings(
    path: Path, code: str, budgets: SourceBudgets, code_lines: Sequence[int]
) -> list[SourceFinding]:
    findings: list[SourceFinding] = []
    for match in _RECORD.finditer(code):
        depth, ending = 1, match.end()
        while ending < len(code) and depth:
            depth += (code[ending] == "{") - (code[ending] == "}")
            ending += 1
        line = code.count("\n", 0, match.start()) + 1
        last = code.count("\n", 0, ending - 1) + 1
        count = sum(line <= number <= last for number in code_lines)
        if depth:
            findings.append(SourceFinding(path, line, "SOURCE_CPP_SYNTAX", "unclosed C++ record"))
        elif count > budgets.class_lines:
            findings.append(
                SourceFinding(
                    path,
                    line,
                    "SOURCE_CLASS_SIZE",
                    f"C++ record has {count} code lines; budget is {budgets.class_lines}",
                )
            )
    return findings


def audit_cpp_file(
    path: Path, budgets: SourceBudgets, *, functions: bool = True
) -> list[SourceFinding]:
    """Audit one source; doctest sources skip function size, which clang-tidy never measured."""
    source = path.read_text(encoding="utf-8")
    code = mask_cpp_non_code(source)
    visible = mask_cpp_non_code(source, preserve_comments=True)
    code_lines = cpp_code_line_numbers(source)
    spans, unclosed = cpp_function_spans(code)
    findings = _record_findings(path, code, budgets, code_lines)
    if functions:
        findings.extend(
            SourceFinding(path, line, "SOURCE_CPP_SYNTAX", "unclosed C++ body or bracket")
            for line in unclosed
        )
        findings.extend(_function_findings(path, spans, code_lines, budgets.function_lines))
    if len(code_lines) > budgets.source_lines:
        findings.append(
            SourceFinding(
                path,
                code_lines[budgets.source_lines],
                "SOURCE_MODULE_SIZE",
                f"C++ source has {len(code_lines)} code lines; budget is {budgets.source_lines}",
            )
        )
    comments = masked_comments(code, visible)
    suppression_findings, _suppressions = analyze_cpp_suppressions(path, visible, code)
    findings.extend(suppression_findings)
    return apply_source_exceptions(
        path,
        findings,
        comments,
        _declarations(code, spans),
        native_language="cpp",
    )


def cpp_source_paths(root: Path, component_ids: Sequence[str]) -> tuple[Path, ...]:
    if "cpp_hip" not in component_ids and HARDWARE_LIMITS_COMPONENT_ID not in component_ids:
        return ()
    roots = () if "cpp_hip" not in component_ids else (*CPP_PRODUCTION_ROOTS, *CPP_TEST_ROOTS)
    paths: set[Path] = set()
    production, tests = hardware_limits_source_paths(root)
    paths.update((*production, *tests))
    for relative in roots:
        directory = root / relative
        if directory.is_symlink() or not directory.is_dir():
            raise RegistryError(f"C++ source root is not regular: {relative}")
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise RegistryError(f"C++ source is a symlink: {path}")
            logical = path.relative_to(root).as_posix()
            if logical in CONTROL_PATHS or logical.startswith("src/cpp/test/vendor/"):
                continue
            if path.is_file() and path.suffix in CPP_SOURCE_SUFFIXES:
                paths.add(path)
    return tuple(sorted(paths))


def audit_registered_cpp(
    root: Path, components: Sequence[QualityComponent]
) -> tuple[SourceFinding, ...]:
    selected = tuple(
        item
        for item in components
        if item.component_id in {"cpp_hip", "cpp_kokkos", HARDWARE_LIMITS_COMPONENT_ID}
    )
    if not selected:
        return ()
    identifiers = tuple(item.component_id for item in selected)
    paths = cpp_source_paths(root, identifiers)
    tests = frozenset(cpp_test_paths(root, identifiers))
    return tuple(
        finding
        for path in paths
        for finding in audit_cpp_file(path, selected[0].source_budgets, functions=path not in tests)
    )


def registered_cpp_suppressions(
    root: Path, components: Sequence[QualityComponent]
) -> tuple[CppSuppression, ...]:
    selected = tuple(
        item.component_id
        for item in components
        if item.component_id in {"cpp_hip", "cpp_kokkos", HARDWARE_LIMITS_COMPONENT_ID}
    )
    return cpp_admitted_suppressions(cpp_source_paths(root, selected)) if selected else ()


__all__ = [
    "CONTROL_PATHS",
    "CppFunctionSpan",
    "CppSuppression",
    "audit_cpp_file",
    "audit_registered_cpp",
    "cpp_admitted_suppressions",
    "cpp_declarations",
    "cpp_function_spans",
    "cpp_scope_header",
    "cpp_source_paths",
    "registered_cpp_suppressions",
]
