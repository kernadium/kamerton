"""C# lines are at most 120 characters, unless only a string literal or a URL makes them longer."""

import configparser
from pathlib import Path

import pytest
from kamerton_quality.csharp.audit import LINE_CHARACTERS, audit_csharp_file
from kamerton_quality.gate_registry import SourceBudgets

_BUDGETS = SourceBudgets(source_lines=450, function_lines=80, class_lines=300, mccabe=10)
_ROOT = Path(__file__).resolve().parents[4]


def _code(width: int) -> str:
    """A statement of exactly ``width`` characters without any literal."""
    prefix = "        var total = "
    return prefix + "first + " * ((width - len(prefix) - 6) // 8) + "second;"


def _padded(line: str, width: int) -> str:
    return line + " " * (width - len(line)) if len(line) < width else line


def _width_lines(source: Path) -> list[int]:
    findings = audit_csharp_file(source, _BUDGETS)
    return [finding.line_number for finding in findings if finding.rule_id == "SOURCE_LINE_WIDTH"]


def _write_class_line(tmp_path: Path, line: str) -> Path:
    source = tmp_path / "Sample.cs"
    source.write_text(f"namespace Sample;\n\ninternal static class Holder\n{{\n{line}\n}}\n")
    return source


@pytest.mark.parametrize(
    "line",
    (
        pytest.param("        var total = " + "first + " * 13 + "second;", id="long-code"),
        pytest.param(
            "        var total = first + second + third + fourth + fifth + sixth + seventh + eighth"
            ' + ninth + tenth + eleventh + Format("' + "x" * 40 + '");',
            id="code-still-long-without-the-string",
        ),
    ),
)
def test_should_flag_a_long_line_when_its_code_is_long(tmp_path: Path, line: str) -> None:
    # Given: one C# line longer than the limit because of its code
    assert len(line) > LINE_CHARACTERS
    source = _write_class_line(tmp_path, line)
    # When: the C# source audit reads it
    widths = _width_lines(source)
    # Then: the width rule fires on that line
    assert widths == [5]


@pytest.mark.parametrize(
    "line",
    (
        pytest.param(
            '        var message = "' + "x" * 130 + '";', id="long-only-because-of-a-string"
        ),
        pytest.param('        var message = @"' + "x" * 130 + '";', id="long-verbatim-string"),
        pytest.param(
            "        // See https://example.org/" + "path/" * 25 + " for the format.",
            id="long-only-because-of-a-url",
        ),
    ),
)
def test_should_accept_a_long_line_when_only_a_literal_or_url_makes_it_long(
    tmp_path: Path, line: str
) -> None:
    # Given: one C# line longer than the limit only because of a literal or a URL
    assert len(line) > LINE_CHARACTERS
    source = _write_class_line(tmp_path, line)
    # When: the C# source audit reads it
    widths = _width_lines(source)
    # Then: the width rule does not fire
    assert widths == []


def _line_of_width(width: int) -> str:
    line = _padded(_code(width - 1), width - 1) + ";"
    assert len(line) == width
    return line


def test_should_accept_a_code_line_when_it_is_exactly_the_limit(tmp_path: Path) -> None:
    # Given: a code line of exactly the limit
    source = _write_class_line(tmp_path, _line_of_width(LINE_CHARACTERS))
    # When: the audit reads it
    widths = _width_lines(source)
    # Then: it is not a finding
    assert widths == []


def test_should_flag_a_code_line_when_it_is_one_character_over_the_limit(tmp_path: Path) -> None:
    # Given: a code line one character longer than the limit
    source = _write_class_line(tmp_path, _line_of_width(LINE_CHARACTERS + 1))
    # When: the audit reads it
    widths = _width_lines(source)
    # Then: it is a finding
    assert widths == [5]


def test_should_accept_a_long_raw_string_line_when_it_spans_several_lines(tmp_path: Path) -> None:
    # Given: a raw string literal with one long line inside it
    body = '        var text = """\n' + "x" * 150 + '\n            """;'
    source = tmp_path / "Sample.cs"
    source.write_text(f"namespace Sample;\n\ninternal static class Holder\n{{\n{body}\n}}\n")
    # When: the audit reads it
    findings = audit_csharp_file(source, _BUDGETS)
    # Then: the literal's long line is not a width finding
    assert not [finding for finding in findings if finding.rule_id == "SOURCE_LINE_WIDTH"]


def test_should_match_the_formatter_width_when_editorconfig_is_read() -> None:
    # Given: the root .editorconfig, which the C# formatter and IDEs read
    # .editorconfig starts with a section-less "root = true", which configparser needs a header for.
    text = (_ROOT / ".editorconfig").read_text(encoding="utf-8")
    settings = configparser.ConfigParser(interpolation=None)
    settings.read_string("[top]\n" + text)
    # When: its C# line length is read
    configured = settings["*.cs"]["max_line_length"]
    # Then: it is the audit's limit, so the formatter and the check agree
    assert int(configured) == LINE_CHARACTERS


def test_should_refuse_a_site_exception_when_it_names_the_width_rule(tmp_path: Path) -> None:
    # Given: a long code line with a local exception marker naming the width rule. Only literals
    # and URLs excuse width; there is deliberately no per-line exception for it.
    line = "        var total = " + "first + " * 13 + "second;"
    marker = "        // source-exception: rules=SOURCE_LINE_WIDTH; reason=long; owner=team"
    source = tmp_path / "Sample.cs"
    source.write_text(
        f"namespace Sample;\n\ninternal static class Holder\n{{\n{marker}\n{line}\n}}\n"
    )
    # When: the audit reads it
    rules = [finding.rule_id for finding in audit_csharp_file(source, _BUDGETS)]
    # Then: the width finding stays, and the marker itself is refused
    assert "SOURCE_LINE_WIDTH" in rules
    assert "SOURCE_SUPPRESSION_FORBIDDEN" in rules


_LONG_NAME = "Company.Product.Component." + "Segment." * 16 + "Type"


def _write_directive_line(tmp_path: Path, line: str) -> Path:
    assert len(line) > LINE_CHARACTERS
    source = tmp_path / "Sample.cs"
    source.write_text(f"{line}\n\nnamespace Sample;\n\ninternal static class Holder\n{{\n}}\n")
    return source


@pytest.mark.parametrize(
    "line",
    (
        pytest.param(f"using {_LONG_NAME};", id="plain-directive"),
        pytest.param(f"using static {_LONG_NAME};", id="static-directive"),
        pytest.param(f"using Alias = {_LONG_NAME};", id="alias-directive"),
        pytest.param(f"global using {_LONG_NAME};", id="global-directive"),
        pytest.param(f"global using static {_LONG_NAME};", id="global-static-directive"),
        pytest.param(f"using Pair = ({_LONG_NAME}, int);", id="alias-tuple-directive"),
        pytest.param(f"global using Alias = {_LONG_NAME}<", id="global-generic-alias-header"),
        pytest.param(f"using Alias = {_LONG_NAME}<", id="generic-alias-header"),
    ),
)
def test_should_exempt_a_long_line_when_it_is_a_using_directive(tmp_path: Path, line: str) -> None:
    # Given: one line longer than the limit that is a using directive
    source = _write_directive_line(tmp_path, line)
    # When: the C# source audit reads it
    widths = _width_lines(source)
    # Then: the width rule does not fire
    assert widths == []


@pytest.mark.parametrize(
    "line",
    (
        pytest.param(f"using var handle = Open({_LONG_NAME}, first, second);", id="declaration"),
        pytest.param(f"using var ordered = {_LONG_NAME} <", id="declaration-less-than"),
        pytest.param(f"using (var handle = Open({_LONG_NAME}, first, second))", id="statement"),
        pytest.param(
            f"using (resource) Execute({_LONG_NAME}, first, second);", id="statement-call"
        ),
        pytest.param(
            f"using Stream stream = Open({_LONG_NAME}, first, second);", id="typed-declaration"
        ),
        pytest.param(f"var using_name = {_LONG_NAME} + first + second + third;", id="plain-code"),
    ),
)
def test_should_flag_a_long_line_when_it_is_code_that_starts_like_a_using_directive(
    tmp_path: Path, line: str
) -> None:
    # Given: one line longer than the limit that is code, not a using directive
    source = _write_directive_line(tmp_path, line)
    # When: the C# source audit reads it
    widths = _width_lines(source)
    # Then: the width rule fires on the first line
    assert widths == [1]


def test_should_accept_multiline_generic_global_using_headers_when_bindings_are_audited() -> None:
    # Given: the committed multi-line generic global using binding files under src/dotnet.
    binding_files = sorted((_ROOT / "src/dotnet").rglob("OptimizerSupportBindings.cs"))
    assert binding_files
    # When: the C# source audit inspects each binding file.
    width_findings = [
        finding
        for path in binding_files
        for finding in audit_csharp_file(path, _BUDGETS)
        if finding.rule_id == "SOURCE_LINE_WIDTH"
    ]
    # Then: multi-line generic global using alias headers are exempt from line-width failure.
    assert width_findings == []
