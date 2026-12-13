"""Doctest adapter for the existing behavior-test audit and its five rule identities."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..source_audit.source_audit_spans import lexical_code_line_numbers
from ..source_ownership.source_ownership import CPP_TEST_ROOTS
from ..source_ownership.source_ownership_roots import (
    CPP_SOURCE_SUFFIXES,
    HARDWARE_LIMITS_COMPONENT_ID,
    hardware_limits_source_paths,
)

_NON_CODE = re.compile(
    r"(?P<comment>//(?:\\\r?\n|[^\r\n])*|/\*.*?\*/)"
    r'|R"(?P<delimiter>[^ ()\\\t\r\n]{0,16})\(.*?\)(?P=delimiter)"'
    r'|"(?:\\.|[^"\\])*"|(?<![A-Za-z0-9_])(?:u8|[uUL])?\'(?:\\.|[^\'\\])*\'',
    re.DOTALL,
)
_LITERAL = re.compile(r'"((?:\\.|[^"\\])*)"')
_TEST = re.compile(r"\bTEST_CASE\s*\((?P<name>[^()]*)\)\s*\{")
_NAME = re.compile(r"Should .+ when .+\Z")
_SECTION = re.compile(r"^[ \t]*//[ \t]*(Given|When|Then):[ \t]*[^\r\n]*[^\W_]", re.MULTILINE)
_COMBINED_SECTION = re.compile(
    r"^[ \t]*//[ \t]*(?:Given|When|Then)(?:[ /,]+(?:Given|When|Then))+:", re.MULTILINE
)
_NUMBER = re.compile(r"\b(?:0[xX][0-9a-fA-F'_]+|\d[\w'.]*(?:[eE][+-]?\d+)?)\b")
_TOLERANCE = re.compile(r"\b(?:doctest::)?Approx\s*\(|\b(?:fabs|abs)\s*\(")
_TOLERANCE_LINE = re.compile(r"^[ \t]*//[ \t]*Tolerance:[ \t]*(?P<text>[^\r\n]*)$")
_PLAIN_LINE_COMMENT = re.compile(r"^[ \t]*//[ \t]*(?P<text>[^\r\n]*)$")
_SECTION_HEADER = re.compile(r"^(?:Given|When|Then|Tolerance):")
_REASON_WORD = re.compile(r"[A-Za-z0-9]{2,}")
_NUMERIC_BOUND = re.compile(
    r"(?<![A-Za-z0-9_])(?:0[xX][0-9a-fA-F'_]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?!-bit\b)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_REASON_PLACEHOLDER = re.compile(
    r"\b(?:todo|tbd|fixme|xxx|wip|placeholder|n/a|close enough|good enough|for now)\b",
    re.IGNORECASE,
)
_REASON_SUPPRESSION = re.compile(
    r"noqa\s*:|\bNOLINT\w*\b|\bNOSONAR\b|type:\s*ignore|#\s*pragma",
    re.IGNORECASE,
)
_STORED_ANSWER_PARTS = frozenset(
    {"selftest", "golden", "goldens", "tolerance-calibration", "tolerance_calibration"}
)
_STORED_ANSWER_NAME = re.compile(
    r"selftest|golden|stored[_-]answer|tolerance[_-]calibration",
    re.IGNORECASE,
)
_STORED_ANSWER_SOURCE = re.compile(
    r"docs/evidence/goldens|selftest-fixtures|spec/assets/"
    r"|\bKAMERTON_ANSWERS_ROOT\b|\banswer_directory\b|\bgolden_directory\b"
    r"|kamerton/(?:artifacts|runner)/selftest"
    r"|(?:[A-Za-z0-9_]+_)?selftest_(?:catalog|fixture|test_support|execution|inventory)\b"
    r"|(?:[A-Za-z0-9_]+_)?selftest\.hpp\b"
    r"|\bread_selftest_inventory\b|\bload_selftest_fixture\b"
    r"|(?:[A-Za-z0-9_]+_)?golden_test_support\b"
    r"|\btensor_value_test_support\b|\btensorpack_test_fixture\b"
    r"|tolerance-calibration|\btolerance_calibration\b|\bTOL-00[12]\b"
    r"|\bq8[_-]hard[_-]case",
    re.IGNORECASE,
)
_STORED_ANSWER_REASON = re.compile(
    r"\bstored[- ]answers?\b|\bgoldens?\b|\bTOL-00[12]\b",
    re.IGNORECASE,
)
_MINIMUM_TOLERANCE_REASON_WORDS = 4
_MINIMUM_PROSE_WORD_LENGTH = 3
_IMPORT = re.compile(
    r"^[ \t]*#[ \t]*include(?:_next)?\b(?:\\\r?\n|[^\r\n])*"
    r"|(?:^[ \t]*|(?<=;)[ \t]*)(?:export\s+)?import\s+[^;]+;",
    re.MULTILINE,
)
_DIRECTIVE = re.compile(r"^[ \t]*#(?:\\\r?\n|[^\r\n])*", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class _CppTest:
    name: str
    line: int
    body: int
    end: int


@dataclass(frozen=True, slots=True)
class ToleranceAnnotation:
    """One C++ // Tolerance: comment block observed by the test-contract checker."""

    path: Path
    line: int
    reason: str

    def render(self, repository_root: Path | None = None) -> str:
        display = (
            self.path.relative_to(repository_root).as_posix()
            if repository_root is not None and self.path.is_relative_to(repository_root)
            else self.path.as_posix()
        )
        return f"{display}:{self.line}: Tolerance: {self.reason}"


@dataclass(frozen=True, slots=True)
class _ToleranceBlock:
    start_line: int
    end_line: int
    first_text: str
    reason: str


@dataclass(frozen=True, slots=True)
class _CppFileContext:
    path: Path
    source: str
    masked: str
    statement_masked: str
    blocks_by_end: dict[int, _ToleranceBlock]
    stored_answer: bool


def mask_cpp_non_code(
    source: str, *, preserve_comments: bool = False, mask_directives: bool = False
) -> str:
    """Preserve C++ offsets/newlines while masking cooked/raw strings, characters and comments.

    ``mask_directives`` also blanks complete preprocessing directives, continuation lines included.
    """

    def blank(match: re.Match[str]) -> str:
        return "".join(character if character in "\r\n" else " " for character in match.group())

    def replacement(match: re.Match[str]) -> str:
        if preserve_comments and match.group("comment") is not None:
            return match.group()
        return blank(match)

    masked = _NON_CODE.sub(replacement, source)
    return _DIRECTIVE.sub(blank, masked) if mask_directives else masked


def cpp_import_ranges(source: str) -> tuple[tuple[int, int], ...]:
    """Exclude only complete include/module-import ranges, not other preprocessing code."""
    masked = mask_cpp_non_code(source)
    directives = tuple(match.span() for match in _DIRECTIVE.finditer(masked))
    return tuple(
        match.span()
        for match in _IMPORT.finditer(masked)
        if match.group().lstrip().startswith("#")
        or not any(start <= match.start() < end for start, end in directives)
    )


def cpp_code_line_numbers(source: str) -> tuple[int, ...]:
    """Count code, including used cooked/raw literal lines and non-import directives."""
    excluded = list(cpp_import_ranges(source))
    literals: list[tuple[int, int]] = []
    for match in _NON_CODE.finditer(source):
        (excluded if match.group("comment") is not None else literals).append(match.span())
    return lexical_code_line_numbers(source, excluded, literals)


def _tests(source: str, masked: str) -> tuple[_CppTest, ...]:
    tests: list[_CppTest] = []
    for match in _TEST.finditer(masked):
        name = "".join(_LITERAL.findall(source[match.start("name") : match.end("name")]))
        body = match.end() - 1
        depth = 1
        ending = body + 1
        while ending < len(masked) and depth:
            depth += (masked[ending] == "{") - (masked[ending] == "}")
            ending += 1
        tests.append(_CppTest(name, source.count("\n", 0, match.start()) + 1, body, ending))
    return tuple(tests)


def cpp_test_paths(repository_root: Path, component_ids: Sequence[str]) -> tuple[Path, ...]:
    """Select all test sources in the registered C++ family profile, without invoking a backend."""

    if "cpp_hip" not in component_ids and HARDWARE_LIMITS_COMPONENT_ID not in component_ids:
        return ()
    roots = () if "cpp_hip" not in component_ids else CPP_TEST_ROOTS
    paths: list[Path] = list(hardware_limits_source_paths(repository_root)[1])
    for root in roots:
        directory = repository_root / root
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"C++ test root is not regular: {root}")
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"C++ test source is a symlink: {path}")
            if path.is_file() and path.suffix in CPP_SOURCE_SUFFIXES:
                paths.append(path)
    return tuple(sorted(paths))


def _strip_cpp_comments_only(source: str) -> str:
    def blank(match: re.Match[str]) -> str:
        if match.group("comment") is None:
            return match.group()
        return "".join(character if character in "\r\n" else " " for character in match.group())

    return _NON_CODE.sub(blank, source)


def _mask_cpp_non_line_comments(source: str) -> str:
    """Keep only // line comments intact; replace literals and /* */ comments with '_'."""

    def replacement(match: re.Match[str]) -> str:
        comment = match.group("comment")
        if comment is not None and comment.startswith("//"):
            return comment
        return "".join(character if character in "\r\n" else "_" for character in match.group())

    return _NON_CODE.sub(replacement, source)


def _mask_directives_as_boundaries(masked: str) -> str:
    """Replace preprocessing directive lines with ';' so statements never cross directives."""

    def replacement(match: re.Match[str]) -> str:
        return "".join(character if character in "\r\n" else ";" for character in match.group())

    return _DIRECTIVE.sub(replacement, masked)


def _is_stored_answer_test(path: Path, source: str) -> bool:
    if any(part.lower() in _STORED_ANSWER_PARTS for part in path.parts[:-1]):
        return True
    if _STORED_ANSWER_NAME.search(path.name) is not None:
        return True
    return _STORED_ANSWER_SOURCE.search(_strip_cpp_comments_only(source)) is not None


def _tolerance_blocks(comments_text: str) -> tuple[_ToleranceBlock, ...]:
    lines = comments_text.splitlines()
    blocks: list[_ToleranceBlock] = []
    index = 0
    while index < len(lines):
        match = _TOLERANCE_LINE.match(lines[index])
        if match is None:
            index += 1
            continue
        start_line = index + 1
        first_text = match.group("text").strip()
        parts = [first_text] if first_text else []
        cursor = index + 1
        while cursor < len(lines):
            continuation = _PLAIN_LINE_COMMENT.match(lines[cursor])
            if continuation is None:
                break
            cont_text = continuation.group("text").strip()
            if not cont_text or _SECTION_HEADER.match(cont_text) is not None:
                break
            parts.append(cont_text)
            cursor += 1
        blocks.append(_ToleranceBlock(start_line, cursor, first_text, " ".join(parts)))
        index = cursor
    return tuple(blocks)


def _is_valid_tolerance_reason(block: _ToleranceBlock) -> bool:
    if not block.first_text:
        return False
    if _REASON_PLACEHOLDER.search(block.reason) or _REASON_SUPPRESSION.search(block.reason):
        return False
    if _STORED_ANSWER_REASON.search(block.reason):
        return False
    distinct_words = {word.lower() for word in _REASON_WORD.findall(block.reason)}
    has_prose_word = any(
        any(character.isalpha() for character in word) and len(word) >= _MINIMUM_PROSE_WORD_LENGTH
        for word in distinct_words
    )
    has_bound = _NUMERIC_BOUND.search(block.reason) is not None
    return len(distinct_words) >= _MINIMUM_TOLERANCE_REASON_WORDS and has_prose_word and has_bound


def _statement_start_line(source: str, masked: str, test: _CppTest, offset_in_body: int) -> int:
    absolute_pos = test.body + offset_in_body
    cursor = absolute_pos - 1
    while cursor > test.body and masked[cursor] not in ";{}":
        cursor -= 1
    statement_start = cursor + 1
    while statement_start < absolute_pos and masked[statement_start].isspace():
        statement_start += 1
    return source.count("\n", 0, statement_start) + 1


def _has_unjustified_tolerance(context: _CppFileContext, test: _CppTest) -> bool:
    code = context.masked[test.body : test.end]
    for match in _TOLERANCE.finditer(code):
        if context.stored_answer:
            return True
        stmt_line = _statement_start_line(
            context.source, context.statement_masked, test, match.start()
        )
        block = context.blocks_by_end.get(stmt_line - 1)
        if block is None or not _is_valid_tolerance_reason(block):
            return True
    return False


def cpp_tolerance_annotations(test_paths: Sequence[Path]) -> tuple[ToleranceAnnotation, ...]:
    """List every // Tolerance: comment block present in the audited C++ test sources."""
    annotations: list[ToleranceAnnotation] = []
    for path in test_paths:
        source = path.read_text(encoding="utf-8")
        line_comments = _mask_cpp_non_line_comments(source)
        annotations.extend(
            ToleranceAnnotation(path, block.start_line, block.reason)
            for block in _tolerance_blocks(line_comments)
        )
    return tuple(annotations)


def _test_findings(context: _CppFileContext, test: _CppTest) -> tuple[str, ...]:
    findings: list[str] = []
    body = context.source[test.body : test.end]
    comments = mask_cpp_non_code(body, preserve_comments=True)
    labels = _SECTION.findall(comments)
    labels.extend(
        match.group(1).title()
        for match in re.finditer(r"\b(GIVEN|WHEN|THEN)\s*\(", context.masked[test.body : test.end])
    )
    if _NAME.fullmatch(test.name) is None:
        findings.append(f"{context.path}:{test.line}: TEST_NAME")
    if not all(label in labels for label in ("Given", "When", "Then")) or (
        _COMBINED_SECTION.search(comments) is not None
    ):
        findings.append(f"{context.path}:{test.line}: TEST_GIVEN_WHEN_THEN")
    code = context.masked[test.body : test.end]
    if re.search(r"\bGENERATE\s*\(", code) and not re.search(r"\b(?:CAPTURE|SUBCASE)\s*\(", code):
        findings.append(f"{context.path}:{test.line}: TEST_PARAMETER_IDS")
    if _has_unjustified_tolerance(context, test):
        findings.append(f"{context.path}:{test.line}: TEST_TOLERANCE_REASON")
    return tuple(findings)


def cpp_test_contract_findings(test_paths: Sequence[Path]) -> tuple[str, ...]:
    """Apply the existing behavior, phase, parameter, duplication and tolerance rules to C++."""

    findings: list[str] = []
    test_count = 0
    for path in test_paths:
        source = path.read_text(encoding="utf-8")
        masked = mask_cpp_non_code(source)
        line_comments = _mask_cpp_non_line_comments(source)
        blocks = _tolerance_blocks(line_comments)
        context = _CppFileContext(
            path,
            source,
            masked,
            _mask_directives_as_boundaries(masked),
            {block.end_line: block for block in blocks},
            _is_stored_answer_test(path, source),
        )
        tests = _tests(source, masked)
        test_count += len(tests)
        shapes: dict[str, int] = {}
        file_has_tolerance_finding = False
        for test in tests:
            test_findings = _test_findings(context, test)
            if any(item.endswith(": TEST_TOLERANCE_REASON") for item in test_findings):
                file_has_tolerance_finding = True
            findings.extend(test_findings)
            shape = " ".join(_NUMBER.sub("0", masked[test.body : test.end]).split())
            if shape in shapes:
                findings.append(f"{path}:{test.line}: TEST_DUPLICATION")
            shapes[shape] = test.line
        if context.stored_answer and blocks and not file_has_tolerance_finding:
            findings.append(f"{path}:{blocks[0].start_line}: TEST_TOLERANCE_REASON")
    if test_count == 0:
        findings.append("TEST_EMPTY: no C++ test case executed")
    return tuple(findings)


def run_test_contract_probe(mutation_id: str, fixture_root: Path, source: str) -> bool:
    """Run an adjacent C++ fixture through the same adapter as the registered test audit."""

    path = fixture_root / "mutation.cpp"
    path.write_text(source, encoding="utf-8")
    findings = cpp_test_contract_findings((path,))
    return bool(findings) and all(item.endswith(f": {mutation_id}") for item in findings)


__all__ = [
    "ToleranceAnnotation",
    "cpp_code_line_numbers",
    "cpp_import_ranges",
    "cpp_test_contract_findings",
    "cpp_test_paths",
    "cpp_tolerance_annotations",
    "mask_cpp_non_code",
]
