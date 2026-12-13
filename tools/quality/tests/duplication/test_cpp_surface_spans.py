"""Exercise complete declaration items across real scanner boundaries."""

from pathlib import Path

import pytest
from kamerton_quality.duplication_rules.cpp_declaration_surface import (
    declaration_groups,
    declaration_surface,
)
from kamerton_quality.duplication_rules.duplication_reports import CloneSite


def test_should_report_exactly_75_uncovered_tokens_when_remainder_reaches_floor() -> None:
    # Given: after a complete prototype, 3 prefix tokens, 36 names and 35 plus signs.
    initializer = "int sum = " + " + ".join(f"value_{index}" for index in range(36)) + ";"
    layout = declaration_surface("void run();\n" + initializer)
    # When: the only difference between the two spans is the final semicolon.
    before = CloneSite("sample.cpp", 1, 2, 0, len(initializer) - 1)
    after = CloneSite("sample.cpp", 1, 2, 0, len(initializer))
    # Then: 74 uncovered tokens may be hidden; the 75th keeps the clone visible.
    assert layout.covers(before)
    assert not layout.covers(after)


def test_should_keep_direct_initializers_reportable_when_computation_exceeds_floor() -> None:
    # Given: one real prototype beside repeated direct initializers exceeding 75 tokens.
    lines = ["void run();"] + [
        f"const Limits limit_{index}(compute_limits(base * 4 + offset(3), seed ^ 7));"
        for index in range(5)
    ]
    # When: a clone spans the whole list.
    layout = declaration_surface("\n".join(lines))
    # Then: the prototype cannot hide the computations.
    assert not layout.covers(CloneSite("limits.cpp", 1, len(lines), 0, len(lines[-1])))


def test_should_keep_group_when_at_least_two_sites_remain(tmp_path: Path) -> None:
    # Given: one exempt prototype and two occurrences with executable statements.
    lines = ["void run();", "void first() { run(); }", "void other() { run(); }"]
    (tmp_path / "sample.cpp").write_text("\n".join(lines), encoding="utf-8")
    exempt, first, other = (
        CloneSite("sample.cpp", row, row, 0, len(line)) for row, line in enumerate(lines, 1)
    )
    # When: hiding the prototype leaves one occurrence in one group, two in the next.
    groups = [frozenset((exempt, first)), frozenset((exempt, first, other))]
    # Then: only the two executable occurrences survive, together in one group.
    assert declaration_groups(tmp_path, groups) == (frozenset((first, other)),)


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(
            "class S { int tag; std::function<int(int)> f = "
            "std::function<int(int)>([](int v) { return v; }); };",
            id="class-member-ctor-lambda",
        ),
        pytest.param(
            "namespace N { int tag; const auto f(make_step([](int v) { return v; })); }",
            id="namespace-call-lambda",
        ),
        pytest.param(
            "class S { int tag; int array[sizeof([] { return 1; }())]; };",
            id="array-bound-lambda",
        ),
        pytest.param(
            "struct S { int tag; int value{[] { return 1; }()}; };",
            id="brace-initializer-lambda",
        ),
        pytest.param(
            "struct S { int tag; auto fn = [] { return 1; }; };",
            id="top-level-member-lambda",
        ),
    ),
)
def test_should_keep_nested_lambda_body_when_beside_complete_items(source: str) -> None:
    # Given: a short declaration span with a complete item and a nested lambda.
    layout = declaration_surface(source)
    # When: the entire span is tested, including the lambda body.
    site = CloneSite("nested.hpp", 1, 1, 0, len(source))
    # Then: even one executable body rules out a declaration-only exemption.
    assert not layout.covers(site)


def test_should_keep_namespace_oneliner_as_code_when_not_a_member_accessor() -> None:
    # Given: a namespace-scope one-liner returning its parameter beside a complete prototype.
    source = "namespace detail {\nvoid run();\nint scale(int factor) { return factor; }\n}"
    layout = declaration_surface(source)
    # When: either the one-liner alone or the enclosing namespace span is checked.
    oneliner = CloneSite("sample.hpp", 3, 3, 0, len("int scale(int factor) { return factor; }"))
    whole = CloneSite("sample.hpp", 1, 4, 0, 1)
    # Then: a namespace-scope function is executable code, never an accessor item.
    assert not layout.covers(oneliner)
    assert not layout.covers(whole)


def test_should_keep_one_token_inside_body_when_surrounded_by_declarations() -> None:
    # Given: a complete accessor, a prototype and a non-accessor method.
    source = (
        "class S {\nint get() { return value; }\nvoid run();\nvoid work() { touch(); }\n"
        "int value;\n};"
    )
    layout = declaration_surface(source)
    # When: a span extends from the accessor up to, then into, the actual method body.
    before = CloneSite("sample.hpp", 2, 4, 0, 12)
    inside = CloneSite("sample.hpp", 2, 4, 0, 15)
    # Then: no amount of surrounding declaration text hides an executable token.
    assert layout.covers(before)
    assert not layout.covers(inside)


def test_should_distinguish_template_constructor_when_span_is_interior() -> None:
    # Given: a transparent constructor, qualified by its class template.
    lines = ["template<class T>", "Wrap<T>::Wrap(T value)", " : lib::Base(value), mine(value) {}"]
    layout = declaration_surface("\n".join(lines))
    # When: one clone includes the whole definition; one covers only the initializer list.
    # Then: complete validated initializers count, but a fragment of one does not.
    assert layout.covers(CloneSite("sample.cpp", 1, 3, 0, len(lines[2])))
    assert layout.covers(CloneSite("sample.cpp", 3, 3, 0, len(lines[2])))
    assert not layout.covers(CloneSite("sample.cpp", 3, 3, 7, 12))


@pytest.mark.parametrize(
    ("value", "surface"),
    (
        pytest.param("std::move(arg.member)", True, id="moved-member"),
        pytest.param("other", False, id="foreign-name"),
        pytest.param("arg.get()", False, id="member-call"),
    ),
)
def test_should_exempt_constructor_only_when_storing_parameters(value: str, surface: bool) -> None:
    # Given: one complete out-of-class constructor.
    line = f"S::S(Arg arg) : field_({value}) {{}}"
    # When: its complete span is classified.
    layout = declaration_surface(line)
    # Then: a foreign variable or an arbitrary call keeps the constructor reportable.
    assert layout.covers(CloneSite("sample.cpp", 1, 1, 0, len(line))) is surface


@pytest.mark.parametrize(
    ("first", "member", "tail", "qualifies"),
    (
        pytest.param("enum Flags {", "one = 1U << 0U", ", two = 2U };", True, id="valid-enum"),
        pytest.param("enum Flags {", "one = 1uz << 0UZ", ", two = 2z };", True, id="size-t-enum"),
        pytest.param(
            "enum Flags {", "one = 1U << 0U", ", two = lookup() };", False, id="call-in-enum"
        ),
        pytest.param(
            "S::S(Arg arg) :",
            "one(arg)",
            ", two(std::move(arg.member)) {}",
            True,
            id="valid-ctor",
        ),
        pytest.param(
            "S::S(Arg arg) :",
            "one(arg)",
            ", two(transform(arg)) {}",
            False,
            id="call-in-ctor-init",
        ),
        pytest.param(
            "S::S(Arg arg) :",
            "one(arg)",
            ", two(arg) { observe(); }",
            False,
            id="nonempty-ctor-body",
        ),
    ),
)
def test_should_require_valid_whole_list_when_exempting_one_member(
    first: str, member: str, tail: str, qualifies: bool
) -> None:
    # Given: the clone sees only the first member; invalid code may follow it off-span.
    layout = declaration_surface(first + "\n" + member + tail)
    # When: the scanner receives exact columns for the member or a strict prefix.
    whole = CloneSite("sample.cpp", 2, 2, 0, len(member))
    prefix = CloneSite("sample.cpp", 2, 2, 0, len(member) - 1)
    # Then: the whole list must qualify and a fragment never supplies a complete item.
    assert layout.covers(whole) is qualifies
    assert not layout.covers(prefix)


def test_should_preserve_calls_when_function_returns_elaborated_type() -> None:
    # Given: the leading struct names a return type, not a scope containing prototypes.
    source = "struct Result make() {\n  mutate();\n  return {};\n}"
    # When: the occurrence covers only the call, with no signature to disambiguate it.
    layout = declaration_surface(source)
    # Then: the scanner uses the surrounding source and retains the executable statement.
    assert not layout.covers(CloneSite("sample.cpp", 2, 2, 0, len("  mutate();")))


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        pytest.param("struct S { int first; int value{5}; int second; };", True, id="brace-init"),
        pytest.param("struct S { int first; ~S() {} int second; };", True, id="empty-destructor"),
        pytest.param(
            "struct S { int first; ~S() = default; int second; };",
            True,
            id="defaulted-destructor",
        ),
        pytest.param(
            "struct S { int first; ~S() { release(); } int second; };",
            False,
            id="nonempty-destructor",
        ),
        pytest.param(
            "struct S { int first; void noop() {} int second; };",
            False,
            id="empty-non-destructor-method",
        ),
        pytest.param(
            "struct S { int first; explicit S(int seed = 0) : first(seed) {} int second; };",
            True,
            id="default-arg-empty-ctor",
        ),
        pytest.param(
            "struct S { int first; explicit S(int seed = compute(0)) : first(seed) {} };",
            False,
            id="default-arg-call-ctor",
        ),
        pytest.param(
            "struct Engine {\n"
            "  void run();\n"
            "  Engine(int seed) : rng_(make_rng(seed, 42)), plan_(build_plan(rng_, seed * 2)) {}\n"
            "};",
            False,
            id="in-class-computing-ctor-empty-body",
        ),
        pytest.param(
            "void run();\n"
            "Engine::Engine(int seed) : rng_(make_rng(seed, 42)), "
            "plan_(build_plan(rng_, seed * 2)) {}",
            False,
            id="out-of-class-computing-ctor-empty-body",
        ),
        pytest.param(
            "struct Engine {\n"
            "  void run();\n"
            "  Engine(int seed) : rng_(make_rng(seed, 42)), "
            "plan_(build_plan(rng_, seed * 2)) { start(seed); }\n"
            "};",
            False,
            id="in-class-computing-ctor-nonempty-body",
        ),
        pytest.param(
            "struct alignas(16) S { S(int x) : x_(x) {} int get() const { return x_; } int x_; };",
            True,
            id="alignas-record-members",
        ),
        pytest.param(
            "struct S {\n"
            "  friend bool operator==(const S&, const S&) = default;\n"
            "  using typename Base::value_type;\n"
            "  auto value() const -> int;\n"
            "  int& operator[](std::size_t index);\n"
            "};",
            True,
            id="operator-using-trailing-return-surface",
        ),
    ),
)
def test_should_handle_narrower_surface_forms_when_scanning_records(
    source: str, expected: bool
) -> None:
    # Given: a record containing declarations, plain brace initializers, or empty special members.
    layout = declaration_surface(source)
    lines = source.splitlines()
    # When: the whole record span is tested.
    site = CloneSite("record.hpp", 1, len(lines), 0, len(lines[-1]))
    # Then: non-body items and empty bodies do not block the span, while real body code does.
    assert layout.covers(site) is expected


def test_should_count_nonempty_brace_initializers_when_checking_token_floor() -> None:
    # Given: one real prototype beside repeated int v{5}; declarations exceeding 75 tokens.
    lines = ["void run();"] + [f"int value_{index}{{5}};" for index in range(15)]
    layout = declaration_surface("\n".join(lines))
    # When: a clone spans the prototype and all non-empty brace initializers.
    site = CloneSite("init.hpp", 1, len(lines), 0, len(lines[-1]))
    # Then: non-empty brace initializers are not items and still trip the 75-token floor.
    assert not layout.covers(site)


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(
            "#if FIRST\nstruct S {\n#else\nstruct T {\n#endif\n  int value;\n};",
            id="two-open-braces-under-if",
        ),
        pytest.param(
            "void work() {\n  int first;\n  int second;\n",
            id="unclosed-function-body",
        ),
        pytest.param(
            "struct S { int value; };\n}\n",
            id="stray-closing-brace",
        ),
    ),
)
def test_should_fail_closed_when_braces_are_unpaired(source: str) -> None:
    # Given: C++ source whose braces do not balance across the file.
    layout = declaration_surface(source)
    lines = source.splitlines()
    # When: any declaration-looking span in that file is evaluated.
    site = CloneSite("unbalanced.hpp", 1, len(lines), 0, len(lines[-1]))
    # Then: unbalanced braces fail closed and never exempt the span.
    assert not layout.covers(site)


def test_should_keep_computing_constructor_initializer_when_span_omits_record_head() -> None:
    # Given: a record prototype beside a constructor whose initializer list computes.
    source = (
        "struct Engine {\n"
        "  void run();\n"
        "  Engine(int seed) : rng_(make_rng(seed, 42)), plan_(build_plan(rng_, seed * 2)) {}\n"
        "};"
    )
    layout = declaration_surface(source)
    lines = source.splitlines()
    # When: a clone covers only the prototype and constructor lines, not the record braces.
    site = CloneSite("engine.hpp", 2, 3, 0, len(lines[2]))
    # Then: the non-storing initializer list counts as body tokens and stays reported.
    assert not layout.covers(site)


@pytest.mark.parametrize(
    ("source", "start_line", "end_line", "expected"),
    (
        pytest.param(
            "#define STEP [](int value)\n"
            "namespace detail {\n"
            "void run();\n"
            "const auto kStep = STEP { return compute(value) + scale(value); };\n"
            "}",
            3,
            4,
            False,
            id="macro-lambda-body",
        ),
        pytest.param(
            "namespace detail {\n"
            "void run();\n"
            "const auto kStep = [](int value)\n"
            "#if FAST\n"
            "  noexcept\n"
            "#endif\n"
            "  { return compute(value) + scale(value); };\n"
            "}",
            2,
            7,
            False,
            id="conditional-lambda-body",
        ),
        pytest.param(
            "namespace detail {\nvoid run();\nconst Point kOrigin = {0, 0};\n}",
            2,
            3,
            True,
            id="plain-brace-initializer-control",
        ),
    ),
)
def test_should_keep_braced_lambda_bodies_reported_when_scanning_initializers(
    source: str, start_line: int, end_line: int, expected: bool
) -> None:
    # Given: a prototype followed by a lambda body or a plain aggregate brace initializer.
    layout = declaration_surface(source)
    lines = source.splitlines()
    # When: the clone spans the prototype and the following braced construct.
    site = CloneSite("lambda.hpp", start_line, end_line, 0, len(lines[end_line - 1]))
    # Then: any brace containing statements stays reportable while plain initializers pass.
    assert layout.covers(site) is expected


def test_should_exempt_header_backed_accessors_in_groups_when_header_resolves_uniquely(
    tmp_path: Path,
) -> None:
    # Given: two files defining out-of-class accessors backed by one quoted project header.
    source = (
        '#include "kamerton/box.hpp"\n'
        "void run();\n"
        "int Box::size() const { return size_; }\n"
        "int Box::count() const { return count_; }\n"
    )
    header = tmp_path / "include/kamerton/box.hpp"
    header.parent.mkdir(parents=True)
    header.write_text("#pragma once\nstruct Box { int size_; int count_; };\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/first.cpp").write_text(source, encoding="utf-8")
    (tmp_path / "src/second.cpp").write_text(source, encoding="utf-8")
    end_column = len("int Box::count() const { return count_; }")
    group = frozenset(
        (
            CloneSite("src/first.cpp", 2, 4, 0, end_column),
            CloneSite("src/second.cpp", 2, 4, 0, end_column),
        )
    )
    # When: declaration_groups filters the clone group against the repository root.
    remaining = declaration_groups(tmp_path, (group,))
    # Then: both header-backed accessor spans are recognized as declaration surface and dropped.
    assert remaining == ()


def test_should_reject_symlink_and_escaping_headers_when_resolving_quoted_includes(
    tmp_path: Path,
) -> None:
    # Given: an external header outside the repository root and a symlink inside the root.
    outside = tmp_path / "outside.hpp"
    outside.write_text("struct Box { int size_; };\n", encoding="utf-8")
    repo_root = tmp_path / "repo"
    (repo_root / "kamerton").mkdir(parents=True)
    (repo_root / "kamerton/box.hpp").symlink_to(outside)
    symlink_source = (
        '#include "kamerton/box.hpp"\nvoid run();\nint Box::size() const { return size_; }'
    )
    escape_source = (
        '#include "../outside.hpp"\nvoid run();\nint Box::size() const { return size_; }'
    )
    (repo_root / "symlink_case.cpp").write_text(symlink_source, encoding="utf-8")
    (repo_root / "escape_case.cpp").write_text(escape_source, encoding="utf-8")
    # When: both files are scanned against repo_root.
    symlink_layout = declaration_surface(
        symlink_source, source_path=repo_root / "symlink_case.cpp", repository_root=repo_root
    )
    escape_layout = declaration_surface(
        escape_source, source_path=repo_root / "escape_case.cpp", repository_root=repo_root
    )
    last_column = len("int Box::size() const { return size_; }")
    # Then: neither symlinks nor escaping parent traversals supply record membership evidence.
    assert not symlink_layout.covers(CloneSite("symlink_case.cpp", 2, 3, 0, last_column))
    assert not escape_layout.covers(CloneSite("escape_case.cpp", 2, 3, 0, last_column))


@pytest.mark.parametrize(
    ("source", "accessor_line", "expected"),
    (
        pytest.param(
            '#include "box.hpp"\ninline int Box::get() const { return value_; }\n',
            2,
            True,
            id="unguarded-impl-header",
        ),
        pytest.param(
            (
                "#ifndef BOX_IMPL_H\n#define BOX_IMPL_H\n"
                '#include "box.hpp"\ninline int Box::get() const { return value_; }\n#endif\n'
            ),
            4,
            True,
            id="whole-file-guarded-impl-header",
        ),
        pytest.param(
            (
                "#ifndef BOX_IMPL_H\n#define BOX_IMPL_H\n"
                '#if 0\n#include "alt.hpp"\n#endif\n#include <live.hpp>\n'
                "extern int value_;\ninline int Box::get() const { return value_; }\n#endif\n"
            ),
            8,
            False,
            id="nested-if-zero-include-inside-guarded-impl-header",
        ),
        pytest.param(
            (
                "#ifndef BOX_IMPL_H\n#define BOX_IMPL_H\n"
                '#ifdef FEATURE_X\n#include "alt.hpp"\n#endif\n#include <live.hpp>\n'
                "extern int value_;\ninline int Box::get() const { return value_; }\n#endif\n"
            ),
            8,
            False,
            id="nested-ifdef-include-inside-guarded-impl-header",
        ),
    ),
)
def test_should_apply_whole_file_include_guard_when_resolving_header_includes(
    tmp_path: Path, source: str, accessor_line: int, expected: bool
) -> None:
    # Given: a repository with box.hpp/alt.hpp declaring value_ and live.hpp omitting it.
    (tmp_path / "box.hpp").write_text("struct Box { int value_; int get() const; };\n")
    (tmp_path / "alt.hpp").write_text("struct Box { int value_; int get() const; };\n")
    (tmp_path / "live.hpp").write_text("struct Box { int get() const; };\n")
    impl_path = tmp_path / "impl.hpp"
    impl_path.write_text(source, encoding="utf-8")
    # When: declaration_surface scans impl.hpp against the repository root.
    layout = declaration_surface(source, source_path=impl_path, repository_root=tmp_path)
    end_column = len("inline int Box::get() const { return value_; }")
    # Then: whole-file guards allow active includes while nested conditional includes stay blocked.
    assert layout.covers(CloneSite("impl.hpp", accessor_line, accessor_line, 0, end_column)) is (
        expected
    )
