"""Length-preserving Python literal and comment masking helpers."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..csharp.audit import CSharpSourceSpan, csharp_source_spans, mask_csharp_non_code
from ..test_contracts.csharp_theory_data import (
    CSharpDocument,
    CSharpTypeIndex,
    build_csharp_type_index,
    csharp_theory_parameter_ids_are_declared,
    load_csharp_documents,
)
from .source_audit_spans import matching_delimiter

_TEST_NAME = re.compile(r"test_should_[a-z0-9_]+_when_[a-z0-9_]+\Z", re.ASCII)
_BDD_TEST_NAME = re.compile(r"should_[a-z0-9_]+\Z", re.ASCII)
_CSHARP_TEST_NAME = re.compile(r"Should[A-Z][A-Za-z0-9]*When[A-Z][A-Za-z0-9]*\Z", re.ASCII)
_CSHARP_TEST_ATTRIBUTE = re.compile(r"\[\s*(?:Xunit\.)?(?P<kind>Fact|Theory)(?:Attribute)?\b")
_CSHARP_SECTION = re.compile(
    r"^[ \t]*//[ \t]*(Given|When|Then):[ \t]*(?=[^\r\n]*[^\W_]).*$", re.MULTILINE
)
_PYTHON_SECTION_DESCRIPTION = re.compile(r"[^\W_]", re.UNICODE)
_CSHARP_DIRECT_TOLERANCE = re.compile(
    r"\b(?:Approximately|BeApproximately|IsClose|AreClose)\s*\(|"
    r"\bAssert\.[A-Za-z]+\s*\([^;\r\n]*Math\.Abs\s*\("
)
_CSHARP_TOLERANCE_ARGUMENT = re.compile(
    r"(?:precision|tolerance)\s*:\s*.+|"
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?[FfDdMm]?|"
    r"[A-Za-z_][A-Za-z0-9_]*(?:Tolerance|Epsilon|Ulp)"
)
_CSHARP_EQUAL = re.compile(r"\bAssert\.Equal\s*\(")
_CSHARP_NUMERIC_LITERAL = re.compile(
    r"(?<![A-Za-z0-9_])(?:0[xX][0-9A-Fa-f_]+|0[bB][01_]+|"
    r"(?:\d[\d_]*(?:\.[\d_]*)?|\.[\d_]+)(?:[eE][+-]?[\d_]+)?)"
    r"[uUlLfFdDmM]{0,2}(?![A-Za-z0-9_])"
)
_CSHARP_KEYWORD_LITERAL = re.compile(r"\b(?:false|null|true)\b")
_MINIMUM_TOLERANCE_ARGUMENT_COUNT = 3


@dataclass(frozen=True, slots=True)
class _CSharpTest:
    span: CSharpSourceSpan
    kind: str
    attributes: str


def mask_non_code(source: str) -> str:
    """Replace Python comments and literals with spaces, retaining newlines."""

    characters = list(source)
    line_offsets = [0]
    for character_offset, character in enumerate(source):
        if character == "\n":
            line_offsets.append(character_offset + 1)
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type not in {tokenize.COMMENT, tokenize.STRING}:
                continue
            start_line, start_column = token.start
            end_line, end_column = token.end
            start_offset = line_offsets[start_line - 1] + start_column
            end_offset = line_offsets[end_line - 1] + end_column
            for mask_offset in range(start_offset, min(end_offset, len(characters))):
                if characters[mask_offset] != "\n":
                    characters[mask_offset] = " "
    except IndentationError, tokenize.TokenError:
        return source
    return "".join(characters)


def section_label_lines(source: str, start_line: int, end_line: int) -> tuple[str, ...]:
    labels: list[str] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type != tokenize.COMMENT or not start_line <= token.start[0] <= end_line:
                continue
            comment = token.string.removeprefix("#").strip()
            label, separator, description = comment.partition(":")
            if separator and re.fullmatch(r"Given\s*/\s*When\s*/\s*Then", label):
                # A combined comment cannot hide beside three otherwise valid labels.
                labels.append("Given/When/Then")
            if (
                label in {"Given", "When", "Then"}
                and separator
                and _PYTHON_SECTION_DESCRIPTION.search(description) is not None
            ):
                labels.append(label)
    except IndentationError, tokenize.TokenError:
        return ()
    return tuple(labels)


def stable_test_shape(statements: Sequence[ast.stmt]) -> str:
    class ConstantMask(ast.NodeTransformer):
        def visit_Constant(self, syntax_node: ast.Constant) -> ast.AST:
            return ast.copy_location(ast.Constant(value=None), syntax_node)

    body = ast.Module(body=list(statements), type_ignores=[])
    return ast.dump(ConstantMask().visit(ast.fix_missing_locations(body)), include_attributes=False)


def python_test_contract_findings(test_paths: Sequence[Path]) -> tuple[str, ...]:
    findings: list[str] = []
    test_count = 0
    for test_path in test_paths:
        source = test_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(test_path))
        except SyntaxError as error:
            findings.append(f"{test_path}:{error.lineno or 1}: TEST_SYNTAX")
            continue
        test_functions = _collected_test_functions(tree)
        test_count += len(test_functions)
        for syntax_node in test_functions:
            findings.extend(_test_function_findings(test_path, source, syntax_node))
        findings.extend(_parameter_id_findings(test_path, tree))
        findings.extend(_duplication_findings(test_path, test_functions))
        findings.extend(_tolerance_findings(test_path, tree))
    if test_count == 0:
        findings.append("TEST_EMPTY: no test function executed")
    return tuple(findings)


def _collected_test_functions(
    tree: ast.Module,
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    function_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    functions.extend(
        statement
        for statement in tree.body
        if isinstance(statement, function_types) and statement.name.startswith(("test_", "should_"))
    )
    for statement in tree.body:
        if not isinstance(statement, ast.ClassDef):
            continue
        prefix = "should_" if statement.name.startswith("When") else "test_"
        if not statement.name.startswith(("When", "Test")):
            continue
        functions.extend(
            child
            for child in statement.body
            if isinstance(child, function_types) and child.name.startswith(prefix)
        )
    return functions


def _test_function_findings(
    test_path: Path,
    source: str,
    syntax_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[str, ...]:
    findings: list[str] = []
    expected_name = _BDD_TEST_NAME if syntax_node.name.startswith("should_") else _TEST_NAME
    if expected_name.fullmatch(syntax_node.name) is None:
        findings.append(f"{test_path}:{syntax_node.lineno}: TEST_NAME")
    ending_line = syntax_node.end_lineno or syntax_node.lineno
    labels = section_label_lines(source, syntax_node.lineno, ending_line)
    if labels != ("Given", "When", "Then"):
        findings.append(f"{test_path}:{syntax_node.lineno}: TEST_GIVEN_WHEN_THEN")
    return tuple(findings)


def _parameter_id_findings(test_path: Path, tree: ast.Module) -> tuple[str, ...]:
    findings: list[str] = []
    for syntax_node in ast.walk(tree):
        if not isinstance(syntax_node, ast.Call) or not isinstance(syntax_node.func, ast.Attribute):
            continue
        if syntax_node.func.attr != "parametrize":
            continue
        ids = next((item.value for item in syntax_node.keywords if item.arg == "ids"), None)
        keyword_ids = (
            isinstance(ids, (ast.List, ast.Tuple))
            and bool(ids.elts)
            and all(
                isinstance(item, ast.Constant) and isinstance(item.value, str) and bool(item.value)
                for item in ids.elts
            )
        )
        rows = syntax_node.args[1] if len(syntax_node.args) > 1 else None
        row_local = (
            isinstance(rows, (ast.List, ast.Tuple))
            and bool(rows.elts)
            and all(_has_literal_pytest_param_id(row) for row in rows.elts)
        )
        if not keyword_ids and not row_local:
            findings.append(f"{test_path}:{syntax_node.lineno}: TEST_PARAMETER_IDS")
    return tuple(findings)


def _has_literal_pytest_param_id(syntax_node: ast.expr) -> bool:
    if not isinstance(syntax_node, ast.Call) or not isinstance(syntax_node.func, ast.Attribute):
        return False
    owner = syntax_node.func.value
    if syntax_node.func.attr != "param" or not isinstance(owner, ast.Name) or owner.id != "pytest":
        return False
    identifier = next((item.value for item in syntax_node.keywords if item.arg == "id"), None)
    return (
        isinstance(identifier, ast.Constant)
        and isinstance(identifier.value, str)
        and bool(identifier.value)
    )


def _duplication_findings(
    test_path: Path, tests: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]
) -> tuple[str, ...]:
    shapes: dict[str, int] = {}
    findings: list[str] = []
    for test in tests:
        test.name = "test_normalized"
        test.decorator_list = []
        shape = stable_test_shape(test.body)
        if shape in shapes:
            findings.append(f"{test_path}:{test.lineno}: TEST_DUPLICATION")
        shapes[shape] = test.lineno
    return tuple(findings)


def _tolerance_findings(test_path: Path, tree: ast.Module) -> tuple[str, ...]:
    tolerant_names = {"allclose", "approx", "isclose"}
    findings: list[str] = []
    for syntax_node in ast.walk(tree):
        if not isinstance(syntax_node, ast.Call):
            continue
        call_name = (
            syntax_node.func.attr
            if isinstance(syntax_node.func, ast.Attribute)
            else syntax_node.func.id
            if isinstance(syntax_node.func, ast.Name)
            else ""
        )
        if call_name in tolerant_names:
            findings.append(f"{test_path}:{syntax_node.lineno}: TEST_TOLERANCE_REASON")
    return tuple(findings)


def _csharp_attributes_before(source: str, masked: str, start_offset: int) -> str:
    source_lines = source[:start_offset].splitlines()
    masked_lines = masked[:start_offset].splitlines()
    blocks: list[str] = []
    index = len(masked_lines) - 1
    while index >= 0:
        stripped = masked_lines[index].strip()
        if not stripped or stripped.startswith("///"):
            index -= 1
            continue
        if not stripped.endswith("]"):
            break
        ending = index
        balance = 0
        while index >= 0:
            balance += masked_lines[index].count("]") - masked_lines[index].count("[")
            if balance == 0:
                break
            index -= 1
        if balance != 0:
            break
        blocks.append("\n".join(source_lines[index : ending + 1]))
        index -= 1
    return "\n".join(reversed(blocks))


def _csharp_tests(
    source: str, masked: str, spans: Sequence[CSharpSourceSpan] | None = None
) -> tuple[_CSharpTest, ...]:
    tests: list[_CSharpTest] = []
    for span in csharp_source_spans(masked) if spans is None else spans:
        if span.kind != "function":
            continue
        attributes = _csharp_attributes_before(source, masked, span.start_offset)
        match = _CSHARP_TEST_ATTRIBUTE.search(attributes)
        if match is not None:
            tests.append(_CSharpTest(span, match.group("kind"), attributes))
    return tuple(tests)


def _csharp_section_labels(source: str, test: _CSharpTest) -> tuple[str, ...]:
    body = source[test.span.start_offset : test.span.end_offset + 1]
    visible_comments = mask_csharp_non_code(body, preserve_comments=True)
    return tuple(_CSHARP_SECTION.findall(visible_comments))


def _csharp_parameter_ids_are_declared(
    document: CSharpDocument, test: _CSharpTest, type_index: CSharpTypeIndex
) -> bool:
    if test.kind != "Theory":
        return True
    origin = type_index.enclosing_type(document.path, test.span.start_offset)
    return csharp_theory_parameter_ids_are_declared(test.attributes, origin, type_index)


def _csharp_arguments(source: str) -> tuple[str, ...]:
    arguments: list[str] = []
    opening = 0
    depth = 0
    for offset, character in enumerate(source):
        if character in "([{":
            depth += 1
        elif character in ")]}" and depth > 0:
            depth -= 1
        elif character == "," and depth == 0:
            arguments.append(source[opening:offset])
            opening = offset + 1
    arguments.append(source[opening:])
    return tuple(arguments)


def _has_csharp_tolerance(body: str) -> bool:
    if _CSHARP_DIRECT_TOLERANCE.search(body) is not None:
        return True
    for match in _CSHARP_EQUAL.finditer(body):
        closing = matching_delimiter(body, match.end() - 1, "(", ")")
        if closing is None:
            continue
        arguments = _csharp_arguments(body[match.end() : closing])
        if len(arguments) >= _MINIMUM_TOLERANCE_ARGUMENT_COUNT and (
            _CSHARP_TOLERANCE_ARGUMENT.fullmatch(arguments[2].strip())
        ):
            return True
    return False


def _csharp_test_shape(source: str, test: _CSharpTest) -> str:
    body = source[test.span.body_offset + 1 : test.span.end_offset]
    without_comments_or_literals = mask_csharp_non_code(body)
    normalized_numbers = _CSHARP_NUMERIC_LITERAL.sub("0", without_comments_or_literals)
    normalized = _CSHARP_KEYWORD_LITERAL.sub("literal", normalized_numbers)
    return " ".join(normalized.split())


def _csharp_test_findings(
    document: CSharpDocument, test: _CSharpTest, type_index: CSharpTypeIndex
) -> list[str]:
    findings: list[str] = []
    line = test.span.line_number
    if _CSHARP_TEST_NAME.fullmatch(test.span.name) is None:
        findings.append(f"{document.path}:{line}: TEST_NAME")
    if _csharp_section_labels(document.source, test) != ("Given", "When", "Then"):
        findings.append(f"{document.path}:{line}: TEST_GIVEN_WHEN_THEN")
    if not _csharp_parameter_ids_are_declared(document, test, type_index):
        findings.append(f"{document.path}:{line}: TEST_PARAMETER_IDS")
    body = document.masked[test.span.body_offset + 1 : test.span.end_offset]
    if _has_csharp_tolerance(body):
        findings.append(f"{document.path}:{line}: TEST_TOLERANCE_REASON")
    return findings


def csharp_test_contract_findings(test_paths: Sequence[Path]) -> tuple[str, ...]:
    documents = load_csharp_documents(test_paths)
    type_index = build_csharp_type_index(documents)
    findings: list[str] = []
    test_count = 0
    for document in documents:
        tests = _csharp_tests(document.source, document.masked, document.spans)
        test_count += len(tests)
        shapes: dict[str, int] = {}
        for test in tests:
            findings.extend(_csharp_test_findings(document, test, type_index))
            shape = _csharp_test_shape(document.source, test)
            if shape in shapes:
                findings.append(f"{document.path}:{test.span.line_number}: TEST_DUPLICATION")
            shapes[shape] = test.span.line_number
    if test_count == 0:
        findings.append("TEST_EMPTY: no C# test method executed")
    return tuple(findings)


__all__ = [
    "csharp_test_contract_findings",
    "mask_non_code",
    "python_test_contract_findings",
    "section_label_lines",
    "stable_test_shape",
]
