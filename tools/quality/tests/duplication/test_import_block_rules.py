"""Each language's real import statements, and nothing else, make an unreported import block."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.duplication_rules.duplication_filters import import_block_groups
from kamerton_quality.duplication_rules.duplication_reports import CloneSite

_TWO_IMPORTS = "from alpha.first import one, two\nimport beta.second as renamed\n"
# A copied line of exactly 74, then 75, generous tokens after the imports.
_UNDER_MINIMUM = _TWO_IMPORTS + "total = alpha" + " + alpha" * 35 + ";\n"
_AT_MINIMUM = _TWO_IMPORTS + "total = alpha" + " + alpha" * 36 + "\n"
_LONG_SUM = "def total(values):\n    return " + " + ".join(
    f"values[{index}]" for index in range(20)
)
# A use inside a macro has no semicolon; the next semicolon ends ordinary code, not an import.
_RUST_MACRO_USE = (
    "macro_rules! bring {\n    ($name:ident) => { use $name::Value }\n}\n"
    "fn total(values: &[i64]) -> i64 {\n    let sum = "
    + " + ".join(f"values[{index}]" for index in range(30))
    + ";\n    sum\n}\n"
)


def _groups(tmp_path: Path, source: str, start_column: int) -> tuple[frozenset[CloneSite], ...]:
    """Two identical files, each with one occurrence spanning the whole source."""
    lines = source.splitlines()
    sites = []
    for name in ("first", "second"):
        (tmp_path / name).write_text(source, encoding="utf-8")
        sites.append(CloneSite(name, 1, len(lines), start_column, len(lines[-1])))
    return (frozenset(sites),)


@pytest.mark.parametrize(
    ("language", "source", "start_column", "expected"),
    (
        pytest.param(
            "python",
            '"""Module."""\nfrom alpha import (\n    one,\n    two,\n)\n' + _TWO_IMPORTS,
            11,
            True,
            id="python-imports-after-docstring-quotes",
        ),
        pytest.param("python", _TWO_IMPORTS + _LONG_SUM, 0, False, id="python-code-after"),
        pytest.param("python", _UNDER_MINIMUM, 0, True, id="python-below-minimum-tokens"),
        pytest.param("python", _AT_MINIMUM, 0, False, id="python-at-minimum-tokens"),
        pytest.param(
            "python", 'TEXT = """\nimport os\nfrom a import b\n"""\n', 0, False, id="python-string"
        ),
        pytest.param(
            "mojo",
            "from alpha.first import one\nfrom .local import (\n    two,\n)\nimport beta\n",
            0,
            True,
            id="mojo-imports",
        ),
        pytest.param("mojo", "fn total() -> Int:\n    return 1\n", 0, False, id="mojo-code"),
        pytest.param(
            "cs",
            "extern alias Other;\nglobal using System;\nusing static System.Math;\n"
            "using Pairs = System.Collections.Generic.List<int>;\n\nnamespace Kamerton.Sample;\n",
            0,
            True,
            id="csharp-directives-before-namespace",
        ),
        pytest.param(
            "cs",
            "using var stream = Open();\nusing (var reader = Read(stream))\n{\n}\n",
            0,
            False,
            id="csharp-using-statements",
        ),
        pytest.param(
            "cpp",
            '#include <vector>\n#include "kamerton/sample.hpp"  // why\n#  include_next <limits>\n',
            0,
            True,
            id="cpp-includes",
        ),
        pytest.param(
            "cpp", "#pragma once\n#ifndef SAMPLE\n#define SAMPLE\n", 0, False, id="cpp-guards"
        ),
        pytest.param(
            "cpp",
            'const char* text = R"(\n#include <vector>\n)";\n',
            0,
            False,
            id="cpp-include-inside-raw-string",
        ),
        pytest.param(
            "rust",
            "use std::fmt;\npub(crate) use crate::alpha::{\n    beta,\n    gamma,\n};\n"
            "extern crate core;\n",
            0,
            True,
            id="rust-use-declarations",
        ),
        pytest.param(
            "rust", "let use_count = 1;\nlet used = use_count;\n", 0, False, id="rust-use-named"
        ),
        pytest.param("rust", _RUST_MACRO_USE, 0, False, id="rust-macro-use-before-code"),
        pytest.param(
            "julia",
            "using Base64: base64encode,\n    base64decode  # codec\nimport LinearAlgebra as LA\n",
            0,
            True,
            id="julia-using-and-import",
        ),
        pytest.param(
            "julia", 'include("first.jl")\ninclude("second.jl")\n', 0, False, id="julia-include"
        ),
    ),
)
def test_should_classify_occurrence_when_language_import_syntax_is_read(
    tmp_path: Path, language: str, source: str, start_column: int, expected: bool
) -> None:
    # Given: Two copies of one source, each reported as a single clone occurrence.
    groups = _groups(tmp_path, source, start_column)
    # When: The language's own import statements are separated from the rest of the copy.
    selected, imports = import_block_groups(tmp_path, language, groups)
    # Then: Only a copy of import statements, with under 75 other tokens, stops being reported.
    assert (selected, imports) == (((), 2) if expected else (groups, 0))


def test_should_keep_code_occurrences_when_an_import_occurrence_leaves_their_group(
    tmp_path: Path,
) -> None:
    # Given: One group joining an import-block occurrence with two copies of real code.
    (tmp_path / "imports.py").write_text(_TWO_IMPORTS * 8, encoding="utf-8")
    (tmp_path / "code.py").write_text(_LONG_SUM + "\n", encoding="utf-8")
    import_site = CloneSite("imports.py", 1, 16)
    code_sites = {CloneSite("code.py", 1, 2), CloneSite("code.py", 1, 1)}
    # When: The import-block occurrence is removed from the group.
    selected, imports = import_block_groups(
        tmp_path, "python", (frozenset({import_site, *code_sites}),)
    )
    # Then: The two code occurrences are still reported together.
    assert selected == (frozenset(code_sites),)
    assert imports == 1
