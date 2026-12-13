"""C# code-LOC controls; physical diagnostics and all registered ceilings stay intact."""

from pathlib import Path

import pytest
from kamerton_quality.csharp.audit import (
    audit_csharp_file,
    csharp_source_spans,
    mask_csharp_non_code,
)
from kamerton_quality.csharp.code_lines import (
    csharp_code_line_numbers,
    csharp_physical_line_count,
)
from kamerton_quality.gate_registry import SourceBudgets

_BUDGETS = SourceBudgets(450, 80, 300, 10)
_DISABLE = (
    "#pragma warning disable CA2201 // negative control: preserve exact exception classification\n"
)
_THROW = 'throw new OutOfMemoryException("TEST_ONLY");\n'
_RESTORE = "#pragma warning restore CA2201\n"
_ARRAY_CONTROL = 'new Exception("TEST_ONLY"),\n'
_LOCAL_CONTROL = 'OutOfMemoryException allocationFailure = new("TEST_ONLY");\n'


def test_should_exclude_tuple_array_and_pointer_imports_when_resource_using_remains_code() -> None:
    # Given: Multiline type aliases and a real resource-management statement share one source.
    source = (
        "using Pair = (\nint First,\nint Second);\n"
        "using unsafe Pointer = int*;\nglobal using static Generic<Type[]>;\n"
        "using (resource) Perform();\n"
    )
    # When: Import-range selection distinguishes type aliases from executable using syntax.
    observed = csharp_code_line_numbers(source)
    # Then: Complete aliases disappear, but the resource's operation is counted.
    assert observed == (6,)


@pytest.mark.parametrize(
    "directive",
    ("#region Users' data", '#error Missing "name', "#warning Users' \"data"),
    ids=("region-apostrophe", "error-quote", "warning-both"),
)
def test_should_not_open_literal_when_directive_contains_quotes(directive: str) -> None:
    # Given: Directive prose contains unmatched quotes, not C# literal tokens.
    source = directive + "\nint first;\n// comment\n\n// comment\nint second;\n#endregion\n"
    # When: The counter skips only the directive's line comment, not later source.
    observed = csharp_code_line_numbers(source)
    # Then: Real blank/comment lines stay excluded after the directive.
    assert observed == (1, 2, 6, 7)


@pytest.mark.parametrize("ending", ("\n", "\r\n", "\r"), ids=("lf", "crlf", "cr"))
@pytest.mark.parametrize("payload", ("\f", '"\u2028"'), ids=("form-feed", "unicode-literal"))
def test_should_share_physical_line_model_when_whitespace_or_endings_vary(
    ending: str, payload: str
) -> None:
    # Given: CRLF/LF/CR separate physical lines; embedded whitespace is not another line.
    source = f"int first = {payload};{ending}// ignored{ending}int second;{ending}"
    expected_physical = 3
    # When: Both the lexical counter and physical diagnostics classify the same source.
    positions = csharp_code_line_numbers(source)
    physical = csharp_physical_line_count(source)
    # Then: No phantom line appears, and a lone-CR comment ends on its own line.
    assert positions == (1, 3)
    assert physical == expected_physical


def test_should_preserve_suppression_guard_when_directive_prose_is_masked(tmp_path: Path) -> None:
    # Given: A forbidden directive and declaration-shaped prose must not confuse the parser.
    path = tmp_path / "Example.cs"
    path.write_text(
        "#region Users' class Fake(int seed)\n#pragma warning disable IDE0005\nclass Example {}\n"
    )
    # When: The existing audit masks directive prose for parsing but retains suppression evidence.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: The real guard still rejects the directive; no fake type/function appears.
    assert [finding.rule_id for finding in findings] == ["SOURCE_SUPPRESSION_FORBIDDEN"]
    assert [
        (span.kind, span.name)
        for span in csharp_source_spans(mask_csharp_non_code(path.read_text()))
    ] == [("class", "Example")]


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        pytest.param(
            "// comment\n\nint value_name = 1; // suffix\n", (3,), id="comments-blank-and-mixed"
        ),
        pytest.param(
            'string text = "https://example/*text*/";\n// outside\n', (1,), id="ordinary-markers"
        ),
        pytest.param(
            "char marker = '/'; // comment\nchar quote = '\\'';\n",
            (1, 2),
            id="characters-and-escapes",
        ),
        pytest.param(
            'string text = @"// body\n\n/* body */\n";\n// outside\n',
            (1, 2, 3, 4),
            id="verbatim-payload",
        ),
        pytest.param(
            'string text = """\n// body\n\n""";\n// outside\n', (1, 2, 3, 4), id="raw-blank-payload"
        ),
        pytest.param(
            'string text = """"\n""" // body\n/* body */\n"""";\n// outside\n',
            (1, 2, 3, 4),
            id="variable-raw-delimiter",
        ),
        pytest.param(
            'string text = $"value {string.Join(", ", values)} // text";\n// outside\n',
            (1,),
            id="interpolated-nested-quotes",
        ),
        pytest.param(
            'string text = $@"prefix {\n// expression comment\nvalue_name\n'
            '} suffix";\n// outside\n',
            (1, 3, 4),
            id="verbatim-interpolation-comment",
        ),
        pytest.param(
            'string text = @$"prefix {\n\nvalue_name\n} suffix";\n',
            (1, 3, 4),
            id="alternate-verbatim-prefix",
        ),
        pytest.param(
            'string text = $$"""\n{ // literal\n{{\n/* expression comment */\n'
            'value_name\n}}\n}\n""";\n// outside\n',
            (1, 2, 3, 5, 6, 7, 8),
            id="raw-interpolation-two-braces",
        ),
        pytest.param(
            'string text = $$"""x{{{string.Join("}", values)}}}y""";\n// outside\n',
            (1,),
            id="raw-extra-literal-braces",
        ),
        pytest.param(
            "/* opening\nend */ int value_name; /* mixed */\n// outside\n",
            (2,),
            id="multiline-comment-end-with-code",
        ),
    ),
)
def test_should_preserve_literal_lines_when_comments_are_excluded(
    source: str, expected: tuple[int, ...]
) -> None:
    # Given: Ordinary, raw, verbatim, character and nested interpolated lexical boundaries.
    # When: The production counter classifies their actual physical positions.
    observed = csharp_code_line_numbers(source)
    # Then: Only real blank/comment code is excluded; used literal payload is never erased.
    assert observed == expected


def test_should_keep_registered_function_ceiling_when_comment_padding_grows(tmp_path: Path) -> None:
    # Given: A tiny method with five hundred physical blank/comment lines, not code lines.
    path = tmp_path / "Example.cs"
    prefix = "public class Example\n{\npublic void Run()\n{\n" + "// teaching explanation\n\n" * 250
    source = prefix + "int value_name = 0;\n}\n}\n"
    path.write_text(source, encoding="utf-8")
    assert audit_csharp_file(path, _BUDGETS) == []
    # When: Actual statements, not explanatory padding, exceed the unchanged eighty-line ceiling.
    path.write_text(
        source.replace(
            "int value_name = 0;\n", "int value_name = 0;\n" + "value_name += 1;\n" * 81
        ),
        encoding="utf-8",
    )
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: Only function size fires and its message exposes both code and physical sizes.
    assert len(findings) == 1
    assert findings[0].rule_id == "SOURCE_FUNCTION_SIZE"
    assert "85 code lines" in findings[0].message
    assert "physical" in findings[0].message
    assert (
        _BUDGETS.source_lines,
        _BUDGETS.function_lines,
        _BUDGETS.class_lines,
        _BUDGETS.mccabe,
    ) == (450, 80, 300, 10)


def test_should_fire_module_ceiling_when_used_raw_payload_exceeds_budget(tmp_path: Path) -> None:
    # Given: A used raw literal whose whitespace-only payload is still part of executable source.
    path = tmp_path / "Payload.cs"
    path.write_text('string payload = """\n' + " \n" * 450 + '""";\n', encoding="utf-8")
    # When: The same production budget counts code without stripping literal contents.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: The actual 452 code lines still trigger the registered 450-line module ceiling.
    assert len(findings) == 1
    assert findings[0].rule_id == "SOURCE_MODULE_SIZE"
    assert "452 code lines (452 physical)" in findings[0].message


@pytest.mark.parametrize("kind", ("class", "record", "struct"), ids=("class", "record", "struct"))
def test_should_measure_type_not_function_when_primary_constructor_is_declared(
    tmp_path: Path, kind: str
) -> None:
    # Given: A primary-constructor type above eighty lines but below three hundred.
    fields = "".join(f"int retained_value_{index} = seed;\n" for index in range(90))
    source = f"internal {kind} Example(int seed)\n{{\n" + fields + "}\n"
    path = tmp_path / "Example.cs"
    path.write_text(source, encoding="utf-8")
    # When: The existing declaration parser and production budgets inspect the actual syntax.
    spans = csharp_source_spans(mask_csharp_non_code(source))
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: It is still a sized type, never a fake oversized function or an exempt declaration.
    assert [(span.kind, span.name) for span in spans] == [("class", "Example")]
    assert findings == []


@pytest.mark.parametrize(
    "header",
    ("internal class Example", "internal class Example(int seed)"),
    ids=("ordinary", "primary"),
)
def test_should_retain_class_ceiling_when_constructor_syntax_changes(
    tmp_path: Path, header: str
) -> None:
    # Given: Ordinary and primary-constructor types exceed three hundred code lines.
    path = tmp_path / "Example.cs"
    fields = "".join(f"int retained_value_{index};\n" for index in range(301))
    path.write_text(header + "\n{\n" + fields + "}\n", encoding="utf-8")
    # When: Type sizing remains enabled after distinguishing primary syntax from a method.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: The real class ceiling fires and no fictitious type-sized function is invented.
    assert [finding.rule_id for finding in findings] == ["SOURCE_CLASS_SIZE"]


def test_should_retain_class_ceiling_when_primary_record_has_no_brace_body(tmp_path: Path) -> None:
    # Given: A positional record stores its real members in the primary declaration itself.
    path = tmp_path / "Example.cs"
    fields = ",\n".join(f"int Member{index}" for index in range(301))
    path.write_text("public record Example(\n" + fields + "\n);\n", encoding="utf-8")
    # When: The type has no brace body and must not disappear after method/type discrimination.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: Its 303 code lines still exceed the unchanged class ceiling, not the method ceiling.
    assert [finding.rule_id for finding in findings] == ["SOURCE_CLASS_SIZE"]
    assert "303 code lines" in findings[0].message


@pytest.mark.parametrize(
    "declaration", ("public void Run()", "public Example()"), ids=("method", "constructor")
)
def test_should_reject_oversized_body_when_real_method_or_constructor_is_declared(
    tmp_path: Path, declaration: str
) -> None:
    # Given: A method or ordinary constructor exceeds the registered function ceiling.
    path = tmp_path / "Example.cs"
    path.write_text(
        "public class Example\n{\nint retained_value;\n"
        + declaration
        + "\n{\n"
        + "retained_value = 1;\n" * 81
        + "}\n}\n",
        encoding="utf-8",
    )
    # When: Primary-constructor recognition does not exempt executable member bodies.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: Exactly the real oversized function is rejected at the unchanged threshold.
    assert [finding.rule_id for finding in findings] == ["SOURCE_FUNCTION_SIZE"]


def test_should_measure_secondary_constructor_when_containing_type_has_primary_constructor(
    tmp_path: Path,
) -> None:
    # Given: A primary-constructor type also has a real large constructor delegating to it.
    path = tmp_path / "Example.cs"
    path.write_text(
        "public class Example(int seed)\n{\nint retained_value = seed;\n"
        "public Example() : this(0)\n{\n" + "retained_value = 1;\n" * 81 + "}\n}\n",
        encoding="utf-8",
    )
    # When: Type headers and executable constructors are distinguished by their declarations.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: The secondary constructor still fires the actual function ceiling.
    assert [finding.rule_id for finding in findings] == ["SOURCE_FUNCTION_SIZE"]


@pytest.mark.parametrize(
    "literal",
    (
        pytest.param('"class Fake(int seed) { }"', id="ordinary"),
        pytest.param('@"record Fake(int seed) { }"', id="verbatim"),
        pytest.param('$"struct Fake(int seed) {{ {1} }}"', id="interpolated"),
        pytest.param('"""\nclass Fake(int seed) { }\n"""', id="raw"),
    ),
)
def test_should_ignore_declaration_words_when_comments_and_literals_are_masked(
    literal: str,
) -> None:
    # Given: Declaration-shaped text is only comment prose or a used string, not a C# type.
    source = (
        "// class Comment(int seed) { }\npublic class Example\n{\npublic string Read()\n{\nreturn "
        + literal
        + ";\n}\n}\n"
    )
    # When: The existing parser scans lexical code rather than the embedded prose.
    spans = csharp_source_spans(mask_csharp_non_code(source))
    # Then: The actual class and actual method are both retained without any fake declaration.
    assert [(span.kind, span.name) for span in spans] == [
        ("class", "Example"),
        ("function", "Read"),
    ]


def _negative_source(body: str) -> str:
    return (
        "using System;\npublic class NegativeFixture\n{\npublic void Run()\n{\n" + body + "}\n}\n"
    )


@pytest.mark.parametrize(
    "directory",
    [
        pytest.param("Engine.Tests", id="dotnet-tests"),
        pytest.param("tests", id="tests"),
        pytest.param("witnesses", id="witnesses"),
    ],
)
@pytest.mark.parametrize("ending", [pytest.param("\n", id="lf"), pytest.param("\r\n", id="crlf")])
@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(_THROW, id="raw-oom-throw"),
        pytest.param(_ARRAY_CONTROL, id="base-exception-array-element"),
        pytest.param('new SystemException("TEST_ONLY"),\n', id="system-array-element"),
        pytest.param('new OutOfMemoryException("TEST_ONLY"),\n', id="oom-array-element"),
        pytest.param('new System.Exception("TEST_ONLY"),\n', id="qualified-array-element"),
        pytest.param(_LOCAL_CONTROL, id="typed-target-new-oom-local"),
        pytest.param(
            'System.OutOfMemoryException failure = new System.OutOfMemoryException("TEST_ONLY");\n',
            id="typed-qualified-oom-local",
        ),
    ],
)
def test_should_allow_exact_control_when_test_pragma_bounds_one_intentional_exception(
    tmp_path: Path, directory: str, ending: str, statement: str
) -> None:
    # Given: A justified CA2201 control encloses one exact allowed throw/constructor
    # and its immediate restore.
    path = tmp_path / directory / "NegativeFixture.cs"
    path.parent.mkdir()
    body = _DISABLE + statement + _RESTORE
    if statement.endswith(",\n"):
        body = "Exception[] failures = [\n" + body + "];\n"
    path.write_bytes(_negative_source(body).replace("\n", ending).encode())
    # When: The ordinary auditor uses real lexical directives in a test or witness file.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: The bounded control permits neither another statement nor a global suppression.
    assert findings == []


@pytest.mark.parametrize(
    "directory,body",
    [
        pytest.param("Engine", _DISABLE + _THROW + _RESTORE, id="production"),
        pytest.param("Engine.TestsExtra", _DISABLE + _THROW + _RESTORE, id="not-test-project"),
        pytest.param("tests", "#pragma warning disable\n" + _THROW + _RESTORE, id="global"),
        pytest.param("tests", "#pragma warning disable CA2201\n" + _THROW + _RESTORE, id="bare"),
        pytest.param(
            "tests", _DISABLE.split(":", 1)[0] + ":   \n" + _THROW + _RESTORE, id="empty-reason"
        ),
        pytest.param("tests", _DISABLE + _THROW, id="missing-restore"),
        pytest.param("tests", _RESTORE, id="unmatched-restore"),
        pytest.param(
            "tests", _DISABLE + _THROW + _RESTORE.replace("CA2201", "CA9999"), id="mismatch"
        ),
        pytest.param(
            "tests", (_DISABLE + _THROW + _RESTORE).replace("CA2201", "CA9999"), id="other-code"
        ),
        pytest.param(
            "tests",
            _DISABLE.replace("CA2201", "CA2201, CA9999") + _THROW + _RESTORE,
            id="multi-code",
        ),
        pytest.param(
            "tests", _DISABLE + _THROW.replace("(", "(\n") + _RESTORE, id="multiline-throw"
        ),
        pytest.param(
            "tests",
            _DISABLE + _THROW.replace(";", "; int extra = 0;") + _RESTORE,
            id="extra-statement",
        ),
        pytest.param("tests", _DISABLE + "// gap\n" + _THROW + _RESTORE, id="not-adjacent-throw"),
        pytest.param("tests", _DISABLE + _THROW + "// gap\n" + _RESTORE, id="not-adjacent-restore"),
        pytest.param(
            "tests",
            _DISABLE + _THROW.replace("OutOfMemoryException", "Exception") + _RESTORE,
            id="not-raw-oom",
        ),
        pytest.param("tests", "#nullable disable\n" + _THROW, id="other-directive"),
        pytest.param(
            "tests",
            '[System.Diagnostics.CodeAnalysis.SuppressMessage("Usage", "CA2201")]\n' + _THROW,
            id="attribute",
        ),
        pytest.param("tests", "// ReSharper disable All\n" + _THROW, id="resharper"),
        pytest.param("tests", "// NOSONAR\n" + _THROW, id="nosonar"),
        pytest.param("Engine", _DISABLE + _ARRAY_CONTROL + _RESTORE, id="production-constructor"),
        pytest.param("Engine", _DISABLE + _LOCAL_CONTROL + _RESTORE, id="production-oom-local"),
        pytest.param("tests", _DISABLE + _ARRAY_CONTROL, id="constructor-missing-restore"),
        pytest.param(
            "tests",
            _DISABLE + "// gap\n" + _ARRAY_CONTROL + _RESTORE,
            id="constructor-not-adjacent",
        ),
        pytest.param(
            "tests",
            _DISABLE + _LOCAL_CONTROL + "// gap\n" + _RESTORE,
            id="local-restore-not-adjacent",
        ),
        pytest.param(
            "tests",
            _DISABLE + 'new InvalidOperationException("TEST_ONLY"),\n' + _RESTORE,
            id="other-constructor-type",
        ),
        pytest.param(
            "tests",
            _DISABLE + 'new OutOfMemoryException("TEST_ONLY");\n' + _RESTORE,
            id="unassigned-constructor",
        ),
        pytest.param(
            "tests",
            _DISABLE + 'var failure = new OutOfMemoryException("TEST_ONLY");\n' + _RESTORE,
            id="implicit-local-type",
        ),
        pytest.param(
            "tests",
            _DISABLE + 'Exception failure = new("TEST_ONLY");\n' + _RESTORE,
            id="other-local-type",
        ),
        pytest.param(
            "tests",
            _DISABLE + 'OutOfMemoryException failure = new Exception("TEST_ONLY");\n' + _RESTORE,
            id="mismatched-local-constructor",
        ),
        pytest.param(
            "tests",
            _DISABLE + "new Exception(), new SystemException(),\n" + _RESTORE,
            id="multiple-constructor-elements",
        ),
        pytest.param(
            "tests",
            _DISABLE + "OutOfMemoryException failure = new(Factory());\n" + _RESTORE,
            id="nested-executable-argument",
        ),
        pytest.param(
            "tests",
            _DISABLE + _LOCAL_CONTROL.rstrip() + " failure.Data.Clear();\n" + _RESTORE,
            id="extra-local-statement",
        ),
        pytest.param(
            "tests",
            _DISABLE + 'new Exception(\n"TEST_ONLY"),\n' + _RESTORE,
            id="multiline-constructor",
        ),
    ],
)
def test_should_reject_suppression_when_negative_control_is_not_precisely_bounded(
    tmp_path: Path, directory: str, body: str
) -> None:
    # Given: A production/global/bare/unbounded/mismatched control or another suppression form.
    path = tmp_path / directory / "NegativeFixture.cs"
    path.parent.mkdir()
    path.write_text(_negative_source(body))
    # When: The same source auditor checks the actual directive and statement boundaries.
    findings = audit_csharp_file(path, _BUDGETS)
    # Then: No unrelated suppression obtains the runtime-OOM test permission.
    assert "SOURCE_SUPPRESSION_FORBIDDEN" in {finding.rule_id for finding in findings}


@pytest.mark.parametrize(
    "kind", [pytest.param("raw", id="raw-string"), pytest.param("comment", id="block-comment")]
)
@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(_THROW, id="throw"),
        pytest.param(_ARRAY_CONTROL, id="array"),
        pytest.param(_LOCAL_CONTROL, id="local"),
    ],
)
def test_should_ignore_lookalike_when_control_directives_are_noncode(
    tmp_path: Path, kind: str, statement: str
) -> None:
    # Given: Directive-shaped text occurs inside a raw string or comment, not lexical directives.
    body = _DISABLE + statement + _RESTORE
    literal = 'string text = """\n' + body + '""";\n' if kind == "raw" else "/*\n" + body + "*/\n"
    path = tmp_path / "tests" / "NegativeFixture.cs"
    path.parent.mkdir()
    path.write_text(_negative_source(literal))
    # When: Existing masking distinguishes literal/comment contents from real directives.
    harmless = audit_csharp_file(path, _BUDGETS)
    path.write_text(_negative_source(literal + "#pragma warning disable CA2201\n" + _THROW))
    forged = audit_csharp_file(path, _BUDGETS)
    # Then: Noncode neither triggers a directive finding nor authorizes a real unbounded disable.
    assert harmless == []
    assert "SOURCE_SUPPRESSION_FORBIDDEN" in {finding.rule_id for finding in forged}
