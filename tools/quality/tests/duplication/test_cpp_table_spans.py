"""The table starts at its declaration or return and ends with its own semicolon."""

import pytest
from kamerton_quality.duplication_rules.duplication_reports import CloneSite
from kamerton_quality.duplication_rules.numeric_tables import cpp_code_layout, is_cpp_numeric_table


def test_should_count_adjacent_complete_tables_when_occurrence_has_no_extra_statement() -> None:
    # Given: two adjacent eight-element tables use different forms of initialization.
    source = (
        "void work() {\n"
        " const UserTable first{0,1,2,3,4,5,6,7};\n"
        " constexpr Other second = {{8,9,10,11,12,13,14,15}};\n"
        " consume(first);\n}\n"
    )
    # When: the occurrence touches both tables but contains only their adjoining ends.
    layout = cpp_code_layout(source)
    # Then: they jointly pass the threshold, but a single extra statement must stay visible.
    assert is_cpp_numeric_table(layout, CloneSite("a.cpp", 2, 3, 35, 18))
    assert not is_cpp_numeric_table(layout, CloneSite("a.cpp", 2, 4))
    assert not is_cpp_numeric_table(layout, CloneSite("a.cpp", 2, 2))


def test_should_distinguish_typed_return_from_member_table_when_checking_scope() -> None:
    # Given: identical sixteen-word aggregates in a class declaration and in a function.
    words = ",".join(str(word) for word in range(16))
    source = (
        f"struct S {{\n const Table member{{{words}}};\n}};\n"
        f"Table f() {{\n return Table{{{words}}};\n}}"
    )
    # When: both spans include their declaration or return and closing semicolon.
    layout = cpp_code_layout(source)
    # Then: only the typed return qualifies under the namespace/block-scope rule.
    assert not is_cpp_numeric_table(layout, CloneSite("a.cpp", 2, 2))
    assert is_cpp_numeric_table(layout, CloneSite("a.cpp", 5, 5))


@pytest.mark.parametrize(
    ("source", "line", "expected"),
    (
        pytest.param(
            "struct alignas(16) Aligned {\n"
            "  static constexpr int kValues[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n"
            "};\n",
            2,
            False,
            id="alignas-struct-member",
        ),
        pytest.param(
            "struct alignas(alignof(double)) Aligned {\n"
            "  static constexpr int kValues[16]{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n"
            "};\n",
            2,
            False,
            id="nested-alignas-struct-member",
        ),
        pytest.param(
            "class Outer {\n"
            "public:\n"
            "  struct alignas(16) Inner {\n"
            "    static constexpr int kValues[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n"
            "  };\n"
            "};\n",
            4,
            False,
            id="public-nested-alignas-member",
        ),
        pytest.param(
            "struct alignas(16) Aligned {\n"
            "  void run() {\n"
            "    static constexpr int kValues[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n"
            "  }\n"
            "};\n",
            3,
            True,
            id="block-scope-inside-alignas-method",
        ),
    ),
)
def test_should_keep_member_table_reported_when_record_uses_alignas(
    source: str, line: int, expected: bool
) -> None:
    # Given: a sixteen-literal static constexpr table inside an alignas record or its method.
    layout = cpp_code_layout(source)
    # When: the numeric-table scope classifier inspects the table's enclosing brace scope.
    result = is_cpp_numeric_table(layout, CloneSite("aligned.hpp", line, line))
    # Then: class-scope member tables stay reported while method block-scope tables qualify.
    assert result is expected


@pytest.mark.parametrize(
    "record_head",
    (
        pytest.param("struct Codebook {", id="plain-struct-control"),
        pytest.param("struct KAMERTON_EXPORT Codebook {", id="export-macro-struct"),
        pytest.param("struct Codebook : Base<kBits + 1> {", id="expression-template-base"),
        pytest.param(
            "struct Codebook : std::integral_constant<int, -1> {",
            id="signed-template-base",
        ),
        pytest.param("typedef struct {", id="typedef-anonymous-struct"),
    ),
)
def test_should_keep_member_table_reported_when_record_head_is_unparsed(record_head: str) -> None:
    # Given: a sixteen-literal static constexpr member table inside a plain or unparsed record head.
    source = (
        f"{record_head}\n"
        "  static constexpr int kValues[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n"
        "};\n"
    )
    layout = cpp_code_layout(source)
    # When: the table line is checked against the numeric-table exemption.
    # Then: every record head stays class scope (failing closed), so the member table is reported.
    assert not is_cpp_numeric_table(layout, CloneSite("codebook.hpp", 2, 2))
