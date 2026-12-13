"""Language-aware test exclusions never turn mixed production spans into clean tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.duplication_rules.duplication_filters import (
    numeric_table_groups,
    production_groups,
    production_groups_with_counts,
)
from kamerton_quality.duplication_rules.duplication_filters import test_bounds as source_test_bounds
from kamerton_quality.duplication_rules.duplication_reports import CloneSite, DuplicationError


def test_should_filter_rust_test_module_when_cfg_attribute_is_real(tmp_path: Path) -> None:
    # Given: Production and inline test modules, plus a raw string containing fake cfg syntax.
    source = (
        'fn production() {}\nconst TEXT: &str = r#"#[cfg(test)] mod fake {}"#;\n'
        "#[cfg(test)]\nmod tests {\n    fn helper() {}\n    #[test]\n    fn checks() {}\n}\n"
    )
    path = tmp_path / "lib.rs"
    path.write_text(source, encoding="utf-8")
    # When: Existing Rust lexical spans bind real attributes to items.
    bounds = source_test_bounds(tmp_path, "rust", "lib.rs")
    # Then: The test module is excluded but production and quoted fake attributes are not.
    assert (3, 8) in bounds
    production_lines = (1, 2)
    assert not any(first <= line <= last for first, last in bounds for line in production_lines)


def test_should_keep_full_rust_test_bound_when_raw_string_contains_closing_brace(
    tmp_path: Path,
) -> None:
    # Given: A Rust test function whose body contains closing braces inside raw and quoted strings.
    source = (
        "#[test]\n"
        "fn should_keep_full_span() {\n"
        '    let text = r#"}"#;\n'
        '    assert_eq!(text, "}");\n'
        "}\n"
    )
    (tmp_path / "brace.rs").write_text(source, encoding="utf-8")
    # When: Rust test bounds are computed on the masked source spans.
    bounds = source_test_bounds(tmp_path, "rust", "brace.rs")
    # Then: The raw-string brace does not truncate the 5-line test bound early.
    assert bounds == ((1, 5),)


@pytest.mark.parametrize(
    ("language", "source", "expected"),
    (
        ("python", "def test_should_work_when_called():\n    assert True\n", (1, 2)),
        ("cpp", 'TEST_CASE("Should work when called") {\n CHECK(true);\n}\n', (1, 3)),
        ("cs", "class Checks {\n [Fact]\n public void ShouldWorkWhenCalled() {\n }\n}\n", (3, 4)),
        ("mojo", "fn test_work():\n    var value = 1\n", (1, 2)),
    ),
    ids=("python", "cpp", "csharp", "mojo"),
)
def test_should_bind_test_body_when_language_marker_is_executable(
    tmp_path: Path, language: str, source: str, expected: tuple[int, int]
) -> None:
    # Given: A test declared using the selected language's real syntax.
    path = tmp_path / "source"
    path.write_text(source, encoding="utf-8")
    # When: The language adapter locates test-only bodies.
    bounds = source_test_bounds(tmp_path, language, "source")
    # Then: The expected physical body is recognized.
    assert expected in bounds


def test_should_keep_mixed_spans_when_test_named_path_contains_production(tmp_path: Path) -> None:
    # Given: Two files named test with a real test and a production helper in each.
    paths = ("test_first.py", "test_second.py")
    source = "def helper():\n    return 1\ndef test_should_work_when_called():\n    assert True\n"
    for path in paths:
        (tmp_path / path).write_text(source, encoding="utf-8")
    tests = frozenset(CloneSite(path, 3, 4) for path in paths)
    mixed = frozenset(CloneSite(path, 1, 4) for path in paths)
    # When: Clone occurrences are filtered by language-aware boundaries, not path names.
    selected = production_groups(tmp_path, "python", (tests, mixed))
    counted, counts = production_groups_with_counts(tmp_path, "python", (tests, mixed))
    # Then: Only wholly test-body clones disappear; the mixed production copies remain.
    assert selected == (mixed,)
    assert counted == selected
    assert counts == {
        "production_clone_occurrences": len(mixed),
        "test_clone_occurrences": len(tests),
    }


def test_should_reject_boundary_when_python_source_is_unparseable(tmp_path: Path) -> None:
    # Given: A broken function declaration cannot establish a test-body boundary.
    (tmp_path / "broken.py").write_text("def test_broken(:\n", encoding="utf-8")
    # When: The Python language adapter parses the source.
    with pytest.raises(SyntaxError):
        # Then: The parser does not manufacture an empty clean result.
        source_test_bounds(tmp_path, "python", "broken.py")


def test_should_reject_boundary_when_language_is_unimplemented(tmp_path: Path) -> None:
    # Given: A source file in an unimplemented language.
    (tmp_path / "source").write_text("source\n", encoding="utf-8")
    # When: A language boundary is requested.
    with pytest.raises(DuplicationError, match="unsupported"):
        # Then: Unsupported handling is explicit, never silently clean.
        source_test_bounds(tmp_path, "unknown", "source")


def test_should_filter_cpp_numeric_literal_table_when_excerpt_has_no_executable_code(
    tmp_path: Path,
) -> None:
    # Given: Two C++ files sharing a static constexpr numeric-literal lookup table with comments.
    table = (
        "#include <array>\n"
        "static constexpr std::array<std::uint32_t, 20> kConstants = {\n"
        "    // Round constants.\n"
        "    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU,\n"
        "    0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U,\n"
        "    -1.0F, +0.5F, 0.25F, -0.125F, 1.5e-3,\n"
        "    0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U,\n"
        "};\n"
    )
    paths = ("alpha.cpp", "beta.cpp")
    for name in paths:
        (tmp_path / name).write_text(table, encoding="utf-8")
    full_group = frozenset(CloneSite(name, 2, 8) for name in paths)
    interior_group = frozenset(CloneSite(name, 4, 7) for name in paths)
    # When: The C++ numeric-table filter inspects both the full table and an interior slice.
    remaining_full, dropped_full = numeric_table_groups(tmp_path, "cpp", (full_group,))
    remaining_interior, dropped_interior = numeric_table_groups(tmp_path, "cpp", (interior_group,))
    # Then: Both the full table declaration and its interior numeric-only slice are filtered out.
    assert remaining_full == ()
    assert dropped_full == len(paths)
    assert remaining_interior == ()
    assert dropped_interior == len(paths)


@pytest.mark.parametrize(
    ("source", "start_line", "end_line"),
    (
        (
            "namespace demo {\n"
            "  struct uint32_t { uint32_t(int); };\n"
            "  uint32_t jobs[] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n"
            "}\n",
            3,
            3,
        ),
        (
            "const WritesToDisk job = {write(0),1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n",
            1,
            1,
        ),
        (
            "static constexpr std::array<WritesToDisk, 16> jobs = make_table"
            "{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n",
            1,
            1,
        ),
        (
            "static const int a[lookup[0]] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n",
            1,
            1,
        ),
        (
            "static const int a[] = {1 + 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};\n",
            1,
            1,
        ),
        (
            "void update(int& output) {\n  output = 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16;\n}\n",
            2,
            2,
        ),
        (
            "static const int a[] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,lookup[index]};\n",
            1,
            1,
        ),
        (
            "int compute() {\n"
            "  return consume(\n"
            "      1, 2, 3, 4, 5, 6, 7, 8,\n"
            "      9, 10, 11, 12, 13, 14, 15, 16, 17, 18);\n"
            "}\n",
            3,
            4,
        ),
        (
            "static constexpr int kNums[16] = {\n"
            "    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};\n"
            "int next_step() { return kNums[0]; }\n",
            1,
            3,
        ),
        (
            "float sum_table() {\n"
            "  static constexpr float kValues[16] = {\n"
            "      1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F,\n"
            "      9.0F, 10.0F, 11.0F, 12.0F, 13.0F, 14.0F, 15.0F, 16.0F};\n"
            "  float total = 0.0F;\n"
            "  for (int index = 0; index < 16; ++index) { total += kValues[index]; }\n"
            "  return total;\n"
            "}\n",
            1,
            8,
        ),
        (
            "int a = 1; int b = 2; int c = 3; int d = 4;\n"
            "int e = 5; int f = 6; int g = 7; int h = 8;\n"
            "int i = 9; int j = 10; int k = 11; int l = 12;\n"
            "int m = 13; int n = 14; int o = 15; int p = 16;\n",
            1,
            4,
        ),
    ),
    ids=(
        "mutable_array",
        "call_inside_initializer",
        "nonliteral_factory",
        "indexed_array_bound",
        "binary_addition_in_initializer",
        "comma_operator_assignment",
        "indexed_lookup_in_initializer",
        "excerpt_inside_call_arguments",
        "table_plus_trailing_function",
        "loop_and_return",
        "repeated_assignments",
    ),
)
def test_should_keep_cpp_block_when_numeric_literals_appear_with_executable_statements(
    tmp_path: Path, source: str, start_line: int, end_line: int
) -> None:
    # Given: Two C++ files with 16+ numeric literals in an expression, assignment, or mixed span.
    paths = ("first.cpp", "second.cpp")
    for name in paths:
        (tmp_path / name).write_text(source, encoding="utf-8")
    group = frozenset(CloneSite(name, start_line, end_line) for name in paths)
    # When: The C++ numeric-table post-filter inspects the clone group.
    remaining, dropped = numeric_table_groups(tmp_path, "cpp", (group,))
    # Then: Executable, non-table, or ambiguous spans are never skipped as numeric tables.
    assert remaining == (group,)
    assert dropped == 0


def test_should_keep_non_table_occurrences_when_group_mixes_table_and_executable_code(
    tmp_path: Path,
) -> None:
    # Given: A clone group containing one pure numeric table and two executable sites.
    table = (
        "static constexpr int kNums[16] = {\n"
        "    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};\n"
    )
    code = "int step() { return 1 + 2 + 3 + 4; }\n"
    (tmp_path / "table.cpp").write_text(table, encoding="utf-8")
    (tmp_path / "exec_a.cpp").write_text(code, encoding="utf-8")
    (tmp_path / "exec_b.cpp").write_text(code, encoding="utf-8")
    table_site = CloneSite("table.cpp", 1, 2)
    exec_sites = frozenset((CloneSite("exec_a.cpp", 1, 1), CloneSite("exec_b.cpp", 1, 1)))
    mixed_group = exec_sites | {table_site}
    # When: The C++ numeric-table post-filter runs fail-closed per occurrence.
    remaining, dropped = numeric_table_groups(tmp_path, "cpp", (mixed_group,))
    # Then: Only the pure table occurrence drops and the two executable occurrences remain.
    assert remaining == (exec_sites,)
    assert dropped == 1


def test_should_leave_non_cpp_numeric_tables_untouched_when_filter_runs(tmp_path: Path) -> None:
    # Given: Two Python files sharing a pure numeric list.
    source = "VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]\n"
    paths = ("one.py", "two.py")
    for name in paths:
        (tmp_path / name).write_text(source, encoding="utf-8")
    group = frozenset(CloneSite(name, 1, 1) for name in paths)
    # When: The numeric-table filter runs on a non-C++ language.
    remaining, dropped = numeric_table_groups(tmp_path, "python", (group,))
    # Then: Non-C++ groups are returned unchanged.
    assert remaining == (group,)
    assert dropped == 0
