"""C++ code-line file, function and record limits beside native control-statement counts."""

from pathlib import Path

import pytest
from kamerton_quality.source_audit.source_audit_cpp import (
    CONTROL_PATHS,
    audit_cpp_file,
    audit_registered_cpp,
    cpp_declarations,
    cpp_source_paths,
)
from kamerton_quality.source_ownership.source_ownership_roots import (
    CPP_PRODUCTION_ROOTS,
    CPP_TEST_ROOTS,
)
from kamerton_quality.test_contracts.cpp_test_contract import mask_cpp_non_code

from tools.quality.tests.source_organization.source_budget_test_support import (
    BUDGETS,
    component,
    marker,
)

_NATIVE = "// NOLINTNEXTLINE(readability-function-size)"


def _body(statements: int, padding: str = "") -> str:
    """Body statements after an opening-brace line; each adds one code line."""
    return "".join(f"  value_name += {index};\n{padding}" for index in range(statements))


@pytest.mark.parametrize(
    "kind",
    (
        pytest.param("class", id="class"),
        pytest.param("struct", id="struct"),
        pytest.param("union", id="union"),
    ),
)
@pytest.mark.parametrize(
    "extra", (pytest.param(0, id="at-ceiling"), pytest.param(1, id="over-ceiling"))
)
def test_should_enforce_record_extent_when_cpp_body_is_counted(
    tmp_path: Path, kind: str, extra: int
) -> None:
    # Given: A balanced record at the physical class ceiling or one line beyond it.
    path = tmp_path / "record.hpp"
    path.write_text(
        f"{kind} Readable {{\n"
        + "    int value_name;\n" * (BUDGETS.class_lines - 2 + extra)
        + "};\n"
    )
    # When: The C++ adapter measures the existing source-size ceiling.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: Only the adjacent over-budget variant fails the class rule.
    assert [finding.rule_id for finding in findings] == (["SOURCE_CLASS_SIZE"] if extra else [])


@pytest.mark.parametrize(
    "extra", (pytest.param(0, id="at-ceiling"), pytest.param(1, id="over-ceiling"))
)
def test_should_enforce_file_extent_when_cpp_source_has_code_lines(
    tmp_path: Path, extra: int
) -> None:
    # Given: A file with the registered code-line count or one extra declaration.
    path = tmp_path / "source.cpp"
    path.write_text("extern int value_name;\n" * (BUDGETS.source_lines + extra))
    # When: File size counts code without documentation padding.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: Only real code beyond the unchanged ceiling fires the same module rule identity.
    assert [finding.rule_id for finding in findings] == (["SOURCE_MODULE_SIZE"] if extra else [])


def test_should_ignore_padding_when_cpp_source_has_only_comments(tmp_path: Path) -> None:
    # Given: More than 450 lines of commentary and whitespace, not C++ code.
    path = tmp_path / "commentary.cpp"
    path.write_text("// explanation\n\n" * (BUDGETS.source_lines + 1))
    # When: The same module counter reads documentation-only source.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: Documentation does not invent an oversized module.
    assert findings == []


def test_should_ignore_literal_records_when_cpp_strings_contain_braces(tmp_path: Path) -> None:
    # Given: Fake declarations inside cooked/raw strings and a template forward argument.
    path = tmp_path / "literals.cpp"
    path.write_text(
        'const char* text = R"tag(class Fake { } NOLINT)tag";\n'
        + "template <class Element>\nstruct Real { int member_name; };\n"
    )
    # When: The existing C++ masker supplies declaration offsets.
    declarations = cpp_declarations(mask_cpp_non_code(path.read_text()))
    # Then: Only the real record is counted; literal suppressions are not directives.
    assert declarations == (("class", 3),)
    assert audit_cpp_file(path, BUDGETS) == []


def test_should_reject_unclosed_record_when_cpp_body_is_incomplete(tmp_path: Path) -> None:
    # Given: A declaration whose balanced closing brace is absent.
    path = tmp_path / "incomplete.cpp"
    path.write_text("struct Readable {\n    int value_name;\n")
    # When: The adapter attempts to measure its extent.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: Missing extent cannot silently become a clean record.
    assert [finding.rule_id for finding in findings] == ["SOURCE_CPP_SYNTAX"]


@pytest.mark.parametrize(
    ("prefix", "rules", "admitted"),
    (
        pytest.param(_NATIVE, "SOURCE_FUNCTION_SIZE,SOURCE_COMPLEXITY", True, id="native-paired"),
        pytest.param(_NATIVE, "SOURCE_COMPLEXITY", True, id="native-complexity"),
        pytest.param("//", "SOURCE_FUNCTION_SIZE", True, id="plain-code-line-size"),
        pytest.param(_NATIVE, "SOURCE_FUNCTION_SIZE", False, id="orphan-native-size"),
        pytest.param(_NATIVE, "SOURCE_MODULE_SIZE,SOURCE_COMPLEXITY", False, id="native-file"),
        pytest.param(_NATIVE, "SOURCE_CLASS_SIZE,SOURCE_COMPLEXITY", False, id="native-class"),
        pytest.param("//", "SOURCE_COMPLEXITY", False, id="plain-native-complexity"),
        pytest.param(
            "// NOLINTBEGIN(readability-function-size)",
            "SOURCE_FUNCTION_SIZE,SOURCE_COMPLEXITY",
            False,
            id="global",
        ),
    ),
)
def test_should_admit_marker_form_when_cpp_exception_names_its_measurement(
    tmp_path: Path, prefix: str, rules: str, admitted: bool
) -> None:
    # Given: A function marker; only clang-tidy's branch count needs a native suppression.
    path = tmp_path / "exception.cpp"
    path.write_text(marker(rules, prefix) + "\nint readable() { return 1; }\n")
    # When: Suppression scope and metadata are checked together.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: A NOLINT must account for complexity, which a plain marker cannot suppress.
    assert bool(findings) is not admitted
    assert all(finding.rule_id == "SOURCE_SUPPRESSION_FORBIDDEN" for finding in findings)


@pytest.mark.parametrize(
    ("statements", "padding", "expected"),
    (
        pytest.param(BUDGETS.function_lines - 2, "", [], id="at-ceiling"),
        pytest.param(BUDGETS.function_lines - 1, "", [(1, "SOURCE_FUNCTION_SIZE")], id="over"),
        pytest.param(BUDGETS.function_lines - 2, "  // why\n\n", [], id="documented-at-ceiling"),
    ),
)
def test_should_count_body_code_lines_when_cpp_function_extent_is_measured(
    tmp_path: Path, statements: int, padding: str, expected: list[tuple[int, str]]
) -> None:
    # Given: A function whose body holds the statements, its return and the closing brace.
    path = tmp_path / "function.cpp"
    path.write_text(
        "int readable(int value_name) {\n"
        + _body(statements, padding)
        + "  return value_name;\n}\n"
    )
    # When: Function size counts code after the opening-brace line, as clang-tidy measured.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: Comments and blank lines are never counted; one more code line fires.
    assert [(finding.line_number, finding.rule_id) for finding in findings] == expected


@pytest.mark.parametrize(
    ("prefix", "suffix", "line"),
    (
        pytest.param(
            "struct Readable {\n  Readable(int value_name) : first_{value_name}, second_(1) {\n",
            "  }\n  int first_;\n  int second_;\n};\n",
            2,
            id="constructor-initializers",
        ),
        pytest.param("auto readable(int value_name) -> int {\n", "}\n", 1, id="trailing-return"),
        pytest.param(
            "template <int Count>\nauto readable(int value_name) -> Width<Count ? 1 : 2> {\n",
            "}\n",
            2,
            id="trailing-return-conditional",
        ),
        pytest.param(
            "struct Readable {\n  int operator()(int value_name) const {\n",
            "  }\n};\n",
            2,
            id="call-operator",
        ),
        pytest.param(
            "int readable(int value_name) try {\n",
            "} catch (...) {\n  return 0;\n}\n",
            1,
            id="function-try-block",
        ),
        pytest.param(
            "template <typename Element>\n[[nodiscard]] Element\nreadable(Element value_name) {\n",
            "}\n",
            3,
            id="template-attribute",
        ),
        pytest.param(
            "namespace kamerton {\nnamespace {\nint readable(int value_name) {\n",
            "}\n} // namespace\n} // namespace kamerton\n",
            3,
            id="nested-namespaces",
        ),
        pytest.param(
            'TEST_SUITE("suite") {\nTEST_CASE("Should read when long") {\n  int value_name = 0;\n',
            "}\n}\n",
            2,
            id="doctest-suite",
        ),
        pytest.param(
            "struct Result readable(int value_name) {\n",
            "}\n",
            1,
            id="elaborated-struct-return",
        ),
        pytest.param(
            "struct alignas(16) Aligned {\n  void readable(int value_name) {\n",
            "  }\n};\n",
            2,
            id="alignas-struct-method",
        ),
        pytest.param(
            "struct Widget {\n  int readable(int value_name) {\n",
            "  }\n};\n",
            2,
            id="plain-struct-control",
        ),
        pytest.param(
            "struct KAMERTON_EXPORT Widget {\n  int readable(int value_name) {\n",
            "  }\n};\n",
            2,
            id="export-macro-struct-method",
        ),
        pytest.param(
            "class Widget : public Base<decltype(kSeed)> {\n  int readable(int value_name) {\n",
            "  }\n};\n",
            2,
            id="decltype-base-class-method",
        ),
        pytest.param(
            'namespace detail __attribute__((visibility("hidden"))) {\n'
            "  int readable(int value_name) {\n",
            "  }\n}\n",
            2,
            id="attributed-namespace-function",
        ),
        pytest.param(
            "const auto readable = [](int value_name) {\n", "};\n", None, id="namespace-lambda"
        ),
    ),
)
def test_should_measure_each_definition_when_cpp_function_heads_vary(
    tmp_path: Path, prefix: str, suffix: str, line: int | None
) -> None:
    # Given: Different definition heads, each before 81 body code lines.
    path = tmp_path / "heads.cpp"
    path.write_text(prefix + _body(BUDGETS.function_lines) + suffix)
    # When: The lexical scanner separates bodies from scopes and initializers.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: Every definition is measured at its name line; a namespace-scope lambda is not one.
    assert [(finding.line_number, finding.rule_id) for finding in findings] == (
        [] if line is None else [(line, "SOURCE_FUNCTION_SIZE")]
    )


@pytest.mark.parametrize(
    ("head", "statements", "expected"),
    (
        pytest.param(
            "int readable(Element value_name)\n  requires requires(Element probe) {\n"
            "    probe.read();\n  }\n{\n",
            BUDGETS.function_lines - 2,
            [],
            id="requires-expression-at-ceiling",
        ),
        pytest.param(
            "int readable(Element value_name)\n  requires requires(Element probe) {\n"
            "    probe.read();\n  }\n{\n",
            BUDGETS.function_lines - 1,
            [(2, "SOURCE_FUNCTION_SIZE")],
            id="requires-expression-over",
        ),
        pytest.param(
            "auto readable(Element value_name) -> int\n"
            "  requires std::integral<Element> && requires { value_name.read(); } {\n",
            BUDGETS.function_lines - 1,
            [(2, "SOURCE_FUNCTION_SIZE")],
            id="trailing-return-conjunction-over",
        ),
    ),
)
def test_should_measure_real_body_when_cpp_requires_clause_holds_requirement_braces(
    tmp_path: Path, head: str, statements: int, expected: list[tuple[int, str]]
) -> None:
    # Given: A trailing requires-clause whose requires-expression braces precede the body.
    path = tmp_path / "constrained.cpp"
    path.write_text(
        "template <class Element>\n" + head + _body(statements) + "  return value_name;\n}\n"
    )
    # When: The scanner reaches the requirement braces before the function body.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: The requirement braces stay with the constraint; the real body alone is counted.
    assert [(finding.line_number, finding.rule_id) for finding in findings] == expected


@pytest.mark.parametrize(
    ("initializers", "statements", "expected"),
    (
        pytest.param(" : first_(0), second_{1}", 77, [], id="at-ceiling"),
        pytest.param(" : first_(0), second_{1}", 78, [(2, "SOURCE_FUNCTION_SIZE")], id="over"),
        pytest.param(
            "\n      : first_(0),\n        second_{1}",
            76,
            [(2, "SOURCE_FUNCTION_SIZE")],
            id="initializer-lines-count-after-try",
        ),
    ),
)
def test_should_count_handlers_when_cpp_constructor_try_block_has_initializers(
    tmp_path: Path, initializers: str, statements: int, expected: list[tuple[int, str]]
) -> None:
    # Given: A constructor function-try-block whose initializer list follows 'try'.
    path = tmp_path / "constructor.cpp"
    path.write_text(
        f"struct Reader {{\n  Reader() try{initializers} {{\n"
        + _body(statements)
        + "  } catch (...) {\n    first_ = 0;\n  }\n  int first_;\n  int second_;\n};\n"
    )
    # When: The scanner meets member initializer braces, the body and then its handler.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: Lines after 'try' through the last handler count, as clang-tidy measured them.
    assert [(finding.line_number, finding.rule_id) for finding in findings] == expected


@pytest.mark.parametrize(
    ("prefix", "expected"),
    (
        pytest.param("//", [], id="plain-size-marker"),
        pytest.param(_NATIVE, [(2, "SOURCE_FUNCTION_SIZE")], id="complexity-only-native"),
    ),
)
def test_should_except_size_only_by_name_when_cpp_function_is_oversized(
    tmp_path: Path, prefix: str, expected: list[tuple[int, str]]
) -> None:
    # Given: An oversized function beneath a size marker or a complexity-only NOLINT marker.
    rules = "SOURCE_FUNCTION_SIZE" if prefix == "//" else "SOURCE_COMPLEXITY"
    path = tmp_path / "excepted.cpp"
    path.write_text(
        marker(rules, prefix)
        + "\nint readable(int value_name) {\n"
        + _body(BUDGETS.function_lines)
        + "}\n"
    )
    # When: The local exception reader binds the marker to the function's name line.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: Only a marker naming function size admits it; a native suppression never hides size.
    assert [(finding.line_number, finding.rule_id) for finding in findings] == expected


def test_should_leave_doctest_functions_unmeasured_when_registered_scope_is_selected(
    tmp_path: Path,
) -> None:
    # Given: The same oversized function in maintained production and in a doctest source.
    for relative in (*CPP_PRODUCTION_ROOTS, *CPP_TEST_ROOTS):
        (tmp_path / relative).mkdir(parents=True, exist_ok=True)
    source = "int readable(int value_name) {\n" + _body(BUDGETS.function_lines) + "}\n"
    production = tmp_path / CPP_PRODUCTION_ROOTS[0] / "production.cpp"
    production.write_text(source)
    (tmp_path / CPP_TEST_ROOTS[0] / "behavior_tests.cpp").write_text(source)
    # When: The registered audit applies function size where native lint measured it.
    findings = audit_registered_cpp(tmp_path, (component("cpp_hip", "cpp"),))
    # Then: Production fires while doctest sources keep only their file and record ceilings.
    assert [(finding.path, finding.rule_id) for finding in findings] == [
        (production, "SOURCE_FUNCTION_SIZE")
    ]


def test_should_reject_unclosed_body_when_cpp_function_is_incomplete(tmp_path: Path) -> None:
    # Given: A function whose closing brace is absent.
    path = tmp_path / "unclosed.cpp"
    path.write_text("int readable(int value_name) {\n  return value_name;\n")
    # When: The scanner attempts to measure its body.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: A missing extent is a syntax refusal, never an unmeasured pass.
    assert [(finding.line_number, finding.rule_id) for finding in findings] == [
        (1, "SOURCE_CPP_SYNTAX")
    ]


@pytest.mark.parametrize(
    ("source", "admitted"),
    (
        pytest.param(
            "// Narrow native conversion. Owner: CPP;\n"
            "// NOLINTNEXTLINE(bugprone-narrowing-conversions)\nint value = 1;\n",
            True,
            id="next-line",
        ),
        pytest.param(
            "// NOLINTEND(bugprone-easily-swappable-parameters)\n"
            "// Native conversion; owner: CPP;\n"
            "// NOLINTNEXTLINE(bugprone-narrowing-conversions)\nint value = 1;\n",
            False,
            id="unmatched-end-not-erased-by-accounted-next-line",
        ),
        pytest.param(
            "// Borrowed value members. Owner:\n// CPP;\n"
            "// NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)\n"
            "class Value { const int member = 1; };\n"
            "// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)\n",
            True,
            id="matched-block",
        ),
        pytest.param(
            "// Missing accountable owner.\n"
            "// NOLINTNEXTLINE(bugprone-narrowing-conversions)\nint value = 1;\n",
            False,
            id="missing-owner",
        ),
        pytest.param(
            "// Owner: CPP;\n// NOLINTNEXTLINE(bugprone-narrowing-conversions)\nint value = 1;\n",
            False,
            id="missing-reason",
        ),
        pytest.param(
            "// Local reason. Owner: CPP;\n// NOLINTBEGIN(bugprone-narrowing-conversions)\n"
            "int value = 1;\n// NOLINTEND(modernize-use-auto)\n",
            False,
            id="mismatched-block",
        ),
        pytest.param(
            "// Local reason. Owner: CPP;\n// NOLINTBEGIN(bugprone-narrowing-conversions)\n"
            "int value = 1;\n",
            False,
            id="unclosed-block",
        ),
        pytest.param(
            "// Local reason. Owner: CPP;\n// NOLINTNEXTLINE(*)\nint value = 1;\n",
            False,
            id="blanket",
        ),
        pytest.param(
            "// Local reason. Owner: CPP;\n// NOLINTNEXTLINE\nint value = 1;\n", False, id="unnamed"
        ),
    ),
)
def test_should_read_local_native_metadata_when_cpp_directives_are_scoped(
    tmp_path: Path, source: str, admitted: bool
) -> None:
    # Given: Existing native reason/owner comments and an exact named local directive.
    path = tmp_path / "native.cpp"
    path.write_text(source)
    # When: The adapter authenticates its native scope independently of budget exceptions.
    findings = audit_cpp_file(path, BUDGETS)
    # Then: Malformed/global scopes remain refusals; complete local scopes are admitted.
    assert bool(findings) is not admitted


def test_should_exclude_exact_vendor_and_controls_when_cpp_owned_sources_are_selected(
    tmp_path: Path,
    cpp_suffix: str,
) -> None:
    # Given: The complete declared roots, exact native controls, vendor, and maintained source.
    for relative in (*CPP_PRODUCTION_ROOTS, *CPP_TEST_ROOTS):
        (tmp_path / relative).mkdir(parents=True, exist_ok=True)
    owned = tmp_path / CPP_PRODUCTION_ROOTS[0] / f"owned{cpp_suffix}"
    for relative in (*CONTROL_PATHS, "src/cpp/test/vendor/doctest/doctest.h"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// reproducible control or third-party\n")
    owned.write_text("extern int value_name; // owned\n" * (BUDGETS.source_lines + 1))
    # When: Only maintained source is projected into the generic budget audit.
    selected = cpp_source_paths(tmp_path, ("cpp_hip",))
    # Then: Native controls still exist for direct invocation, and owned oversize still fails.
    assert selected == (owned,)
    assert all((tmp_path / relative).is_file() for relative in CONTROL_PATHS)
    assert [finding.rule_id for finding in audit_cpp_file(owned, BUDGETS)] == ["SOURCE_MODULE_SIZE"]
