"""Default arguments and type aliases are not declaration-surface exemptions."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from kamerton_quality.duplication_rules.cpp_declaration_items import is_simple_declaration
from kamerton_quality.duplication_rules.cpp_declaration_surface import declaration_surface
from kamerton_quality.duplication_rules.duplication_reports import CloneSite


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        pytest.param("Thing& operator=(Thing&&) = delete;", True, id="deleted-move-assign"),
        pytest.param(
            "friend bool operator==(const Thing&, const Thing&) = default;",
            True,
            id="friend-defaulted-equality",
        ),
        pytest.param("bool operator!=(const Thing&) const;", True, id="inequality-operator"),
        pytest.param(
            "auto operator<=>(const Thing&) const = default;", True, id="spaceship-operator"
        ),
        pytest.param("int& operator[](std::size_t index);", True, id="subscript-operator"),
        pytest.param("void operator()(int value) const;", True, id="call-operator"),
        pytest.param("void operator delete[](void*) noexcept;", True, id="array-delete-operator"),
        pytest.param("explicit operator bool() const;", True, id="conversion-operator"),
        pytest.param("const Thing& value() const && = delete;", True, id="deleted-rvalue-method"),
        pytest.param(
            "template<class T = Default> T value(T) noexcept;",
            True,
            id="template-default-parameter",
        ),
        pytest.param(
            "template<class T = Default> T value(T seed = Default{});",
            False,
            id="function-default-argument",
        ),
        pytest.param("using Base::member;", True, id="using-member"),
        pytest.param("using typename Base::value_type;", True, id="using-typename-member"),
        pytest.param(
            "using typename Base<Element>::value_type;",
            True,
            id="using-typename-template-member",
        ),
        pytest.param("using namespace project::detail;", True, id="using-namespace"),
        pytest.param("using Value = Base::member;", False, id="type-alias"),
        pytest.param("typedef Base::member Value;", False, id="typedef-alias"),
        pytest.param(
            "auto value(int count) const noexcept -> const std::span<Value>&;",
            True,
            id="trailing-return-prototype",
        ),
        pytest.param("auto compute() const -> int override;", True, id="trailing-return-override"),
        pytest.param(
            "auto compute(int count = 1) const -> int;", False, id="trailing-return-default-arg"
        ),
        pytest.param("int count{};", True, id="empty-brace-initializer"),
        pytest.param("int count{5};", False, id="nonempty-brace-initializer"),
        pytest.param(
            "const Limits kLimits(compute_limits(kBase * 4 + offset(3), kSeed ^ 7));",
            False,
            id="direct-init-call",
        ),
        pytest.param(
            'std::unique_ptr<Engine> engine(new Engine(make_device(0, 1), load("w")));',
            False,
            id="direct-init-new",
        ),
        pytest.param(
            "REGISTER_OP(add, a + b * c, launch(grid, block, stream));",
            False,
            id="macro-call-expressions",
        ),
        pytest.param("REGISTER_OP(add, stream);", False, id="macro-call-names"),
        pytest.param("const Flag enabled(true);", False, id="direct-init-bool-literal"),
        pytest.param("Handle owner(new Engine);", False, id="direct-init-new-bare"),
        pytest.param(
            "void bind(const std::span<Value>& values, unsigned long count);",
            True,
            id="templated-prototype",
        ),
    ),
)
def test_should_distinguish_declarations_from_code_when_checking_semicolon_items(
    source: str, expected: bool
) -> None:
    # Given: a complete item outside a function body.
    # When: its syntax is classified.
    # Then: only the specified declaration forms qualify.
    assert is_simple_declaration(source) is expected


@pytest.mark.parametrize(
    ("source", "start_line", "end_line", "expected"),
    (
        pytest.param(
            "struct Box {\n  Owner owner_;\n  int value() const { return this->owner_.value; }\n};",
            3,
            3,
            True,
            id="this-member-chain",
        ),
        pytest.param(
            "struct Box {\n  Owner owner_;\n  int value() const { return owner_.value(); }\n};",
            3,
            3,
            False,
            id="member-call-rejected",
        ),
        pytest.param(
            "struct Box {\n"
            "  Owner owner_;\n"
            "  int reads_;\n"
            "  int value() { ++reads_; return owner_.value; }\n"
            "};",
            4,
            4,
            False,
            id="extra-statement-rejected",
        ),
        pytest.param(
            "int scale(int factor) { return factor; }",
            1,
            1,
            False,
            id="free-function",
        ),
        pytest.param(
            "struct Reader {\n  int value_;\n  int scale(int factor) { return factor; }\n};",
            3,
            3,
            False,
            id="member-returns-parameter",
        ),
        pytest.param(
            "struct Box { int value; };\n"
            "struct Reader { int get(Box input) { return input.value; } };",
            2,
            2,
            False,
            id="parameter-root-with-tail",
        ),
        pytest.param(
            "namespace detail { extern int global; int get(); }\n"
            "int detail::get() { return global; }",
            2,
            2,
            False,
            id="namespace-qualified-free-function",
        ),
        pytest.param(
            "int Unknown::get() const { return value_; }",
            1,
            1,
            False,
            id="ambiguous-out-of-class-qualifier",
        ),
        pytest.param("int constant() { return kGlobal; }", 1, 1, False, id="free-global-return"),
        pytest.param(
            "std::string constant() { return kGlobal; }",
            1,
            1,
            False,
            id="qualified-return-type-free-function",
        ),
        pytest.param(
            "struct Box {\n"
            "  int value_;\n"
            "  friend int hidden(const Box& box) { return box.value_; }\n"
            "};",
            3,
            3,
            False,
            id="leading-friend-function",
        ),
        pytest.param(
            "struct Box {\n  int size_;\n  constexpr friend int limit(Box) { return kLimit; }\n};",
            3,
            3,
            False,
            id="non-leading-friend-function",
        ),
        pytest.param(
            "struct Box {\n  int size_;\n  static int limit() { return kLimit; }\n};",
            3,
            3,
            False,
            id="static-non-member-return",
        ),
        pytest.param(
            "struct Box {\n  int size_;\n  int size() const { return size_; }\n};",
            3,
            3,
            True,
            id="in-class-declared-member",
        ),
        pytest.param(
            "struct Box {\n  int get(int factor) const { return this->value; }\n};",
            2,
            2,
            True,
            id="in-class-this-member",
        ),
        pytest.param(
            "struct Box {\n"
            "  int value_;\n"
            "  int get() const;\n"
            "};\n"
            "int Box::get() const { return value_; }",
            5,
            5,
            True,
            id="out-of-class-declared-record-member",
        ),
        pytest.param(
            "struct Box {\n  int get() const;\n};\nint Box::get() const { return this->value_; }",
            4,
            4,
            True,
            id="out-of-class-record-this-member",
        ),
        pytest.param(
            "struct Box {\n"
            "  int value_;\n"
            "  int get() const;\n"
            "};\n"
            "int Box::get() const { return kGlobal; }",
            5,
            5,
            False,
            id="out-of-class-record-non-member",
        ),
    ),
)
def test_should_require_record_membership_when_checking_accessor_definitions(
    source: str, start_line: int, end_line: int, expected: bool
) -> None:
    # Given: a single-return function definition evaluated through the full surface scanner.
    layout = declaration_surface(source)
    lines = source.splitlines()
    # When: the function's exact line span is tested for declaration-surface coverage.
    site = CloneSite("accessor.hpp", start_line, end_line, 0, len(lines[end_line - 1]))
    # Then: only verified record member accessors qualify; non-members and calls stay code.
    assert layout.covers(site) is expected


@dataclass(frozen=True, slots=True)
class _HeaderCase:
    headers: dict[str, str]
    source: str
    expected: bool
    source_relative: str = "box.cpp"
    start_line: int = 2


_BOX_PAIR_SOURCE = (
    '#include "kamerton/box.hpp"\nvoid run();\n'
    "int Box::size() const { return size_; }\n"
    "int Box::count() const { return count_; }"
)
_BOX_SIZE_SOURCE = (
    '#include "kamerton/box.hpp"\nvoid run();\nint Box::size() const { return size_; }'
)
_BOX_GET_SOURCE = (
    '#include "kamerton/box.hpp"\nextern int value_;\nint Box::get() const { return value_; }'
)
_LIVE_AND_ALT_HEADERS = {
    "live.hpp": "struct Box { int get() const; };\n",
    "alt.hpp": "struct Box { int value_; int get() const; };\n",
}


def _write_repo_files(root: Path, files: dict[str, str]) -> None:
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


@pytest.mark.parametrize(
    "case",
    (
        pytest.param(
            _HeaderCase(
                {"kamerton/box.hpp": "#pragma once\nstruct Box { int size_; int count_; };\n"},
                _BOX_PAIR_SOURCE,
                True,
            ),
            id="direct-pragma-once-header-record",
        ),
        pytest.param(
            _HeaderCase(
                {
                    "kamerton/box.hpp": (
                        "#ifndef KAMERTON_BOX_HPP\n#define KAMERTON_BOX_HPP\n"
                        "struct Box { int size_; int count_; };\n#endif\n"
                    )
                },
                _BOX_PAIR_SOURCE,
                True,
            ),
            id="include-guarded-header-record",
        ),
        pytest.param(
            _HeaderCase(
                {
                    "include/kamerton/box.hpp": (
                        "namespace kamerton::core {\n"
                        "class Box final { int size_; int count_; };\n}\n"
                    )
                },
                (
                    '#include "kamerton/box.hpp"\nnamespace kamerton::core {\nvoid run();\n'
                    "int Box::size() const { return size_; }\n"
                    "int Box::count() const { return count_; }\n}"
                ),
                True,
                source_relative="source/box.cpp",
            ),
            id="unique-suffix-quoted-header-namespace-record",
        ),
        pytest.param(
            _HeaderCase(
                {"kamerton/box.hpp": "namespace detail { extern int size_; int size(); }\n"},
                '#include "kamerton/box.hpp"\nvoid run();\nint detail::size() { return size_; }',
                False,
            ),
            id="header-namespace-qualifier-reported",
        ),
        pytest.param(
            _HeaderCase(
                {"kamerton/box.hpp": "struct Box { int size_; int count_; };\n"},
                (
                    '#include "kamerton/box.hpp"\nvoid run();\n'
                    "int Box::other() const { return global_val; }"
                ),
                False,
            ),
            id="header-undeclared-member-reported",
        ),
        pytest.param(
            _HeaderCase(
                {
                    "first/kamerton/box.hpp": "struct Box { int size_; };\n",
                    "second/kamerton/box.hpp": "struct Box { int size_; };\n",
                },
                _BOX_SIZE_SOURCE,
                False,
                source_relative="source/box.cpp",
            ),
            id="ambiguous-header-path-reported",
        ),
        pytest.param(_HeaderCase({}, _BOX_SIZE_SOURCE, False), id="missing-header-reported"),
        pytest.param(
            _HeaderCase(
                {"kamerton/box.hpp": "struct Box { int size_; };\n"},
                (
                    "#include <kamerton/box.hpp>\nvoid run();\n"
                    "int Box::size() const { return size_; }"
                ),
                False,
            ),
            id="angle-bracket-include-reported",
        ),
        pytest.param(
            _HeaderCase(
                {
                    "kamerton/first.hpp": "struct Box { int size_; };\n",
                    "kamerton/second.hpp": "struct Box { int count_; };\n",
                },
                (
                    '#include "kamerton/first.hpp"\n#include "kamerton/second.hpp"\n'
                    "void run();\nint Box::size() const { return size_; }"
                ),
                False,
                start_line=3,
            ),
            id="duplicate-record-across-headers-reported",
        ),
        pytest.param(
            _HeaderCase(
                _LIVE_AND_ALT_HEADERS,
                (
                    '#if 0\n#include "alt.hpp"\n#endif\n#include <live.hpp>\n'
                    "extern int value_;\nint Box::get() const { return value_; }"
                ),
                False,
                start_line=5,
            ),
            id="disabled-if-zero-include-reported",
        ),
        pytest.param(
            _HeaderCase(
                _LIVE_AND_ALT_HEADERS,
                (
                    '#ifdef FEATURE_X\n#include "alt.hpp"\n#endif\n#include <live.hpp>\n'
                    "extern int value_;\nint Box::get() const { return value_; }"
                ),
                False,
                start_line=5,
            ),
            id="conditional-ifdef-include-reported",
        ),
        pytest.param(
            _HeaderCase(
                {
                    "kamerton/box.hpp": (
                        "#ifdef ALT\nstruct Box { int size() const; int size_; };\n#endif\n"
                    )
                },
                _BOX_SIZE_SOURCE,
                False,
            ),
            id="conditional-header-record-reported",
        ),
        pytest.param(
            _HeaderCase(
                {
                    "kamerton/box.hpp": (
                        "#pragma once\nstruct Box {\n#if 0\n  int value_;\n#endif\n"
                        "  int get() const;\n};\n"
                    )
                },
                _BOX_GET_SOURCE,
                False,
            ),
            id="disabled-if-zero-header-member-reported",
        ),
        pytest.param(
            _HeaderCase(
                {
                    "kamerton/box.hpp": (
                        "#pragma once\nstruct Box {\n#ifdef FEATURE_X\n  int value_;\n#endif\n"
                        "  int get() const;\n};\n"
                    )
                },
                _BOX_GET_SOURCE,
                False,
            ),
            id="conditional-ifdef-header-member-reported",
        ),
        pytest.param(
            _HeaderCase(
                {
                    "kamerton/box.hpp": (
                        "#ifndef KAMERTON_BOX_HPP\n#define KAMERTON_BOX_HPP\n"
                        "struct Box {\n  int size_;\n#ifdef ALT\n  int extra_;\n#endif\n"
                        "};\n#endif\n"
                    )
                },
                (
                    '#include "kamerton/box.hpp"\nvoid run();\n'
                    "int Box::extra() const { return extra_; }"
                ),
                False,
            ),
            id="nested-conditional-member-inside-include-guard-reported",
        ),
    ),
)
def test_should_resolve_record_members_from_unique_quoted_headers_when_checking_accessors(
    tmp_path: Path, case: _HeaderCase
) -> None:
    # Given: a repository root with zero, one, or multiple candidate headers and one C++ file.
    _write_repo_files(tmp_path, {**case.headers, case.source_relative: case.source})
    lines = case.source.splitlines()
    source_file = tmp_path / case.source_relative
    # When: declaration_surface scans the file with its repository root context.
    layout = declaration_surface(case.source, source_path=source_file, repository_root=tmp_path)
    site = CloneSite(case.source_relative, case.start_line, len(lines), 0, len(lines[-1]))
    # Then: only positively active members in an unambiguous quoted project header are exempted.
    assert layout.covers(site) is case.expected
