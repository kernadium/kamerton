"""Controls: copied code and copies of recorded text are reported; import blocks are not.

The language controls run the pinned scanners on each language's real syntax. The recorded-
exception controls are the duplicate-code checker's registered control and mutations, run
through the gate's own command line.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.duplication import scan_language
from kamerton_quality.duplication_rules import gate_controls
from kamerton_quality.duplication_rules.duplication_tools import selected_tools

_REPOSITORY = Path(__file__).resolve().parents[4]
_IMPORT_LINES = 12
_STATEMENTS = 10
# Per language: suffix, one import line, the two files' different separators, and a copied
# function as its opening, one repeated statement and its closing.
_LANGUAGES = {
    "python": (
        "py",
        "from package_{0}.module import first_{0}, second_{0}",
        "MARKER = [1, 2, 3]",
        "def marker():\n    return {{'one': 1}}",
        "def calculate(values):\n    total = 0",
        "    total = total * {0} + values[{0}] - values[{0} + 1]",
        "    return total",
    ),
    "mojo": (
        "mojo",
        "from package_{0}.module import first_{0}, second_{0}",
        "alias MARKER = 3",
        "fn marker() -> Int:\n    return 1",
        "fn calculate(values: List[Int]) -> Int:\n    var total = 0",
        "    total = total * {0} + values[{0}] - values[{0} + 1]",
        "    return total",
    ),
    "julia": (
        "jl",
        "using Package{0}.Module: first_{0}, second_{0}",
        "const MARKER = (1, 2, 3)",
        "marker() = Dict(:one => 1)",
        "function calculate(values)\n    total = 0",
        "    total = total * {0} + values[{0} + 1] - values[{0} + 2]",
        "    return total\nend",
    ),
    "rust": (
        "rs",
        "use package_{0}::module::{{first_{0}, second_{0}}};",
        "const MARKER: [u8; 3] = [1, 2, 3];",
        'static MARKER: &str = "marker";',
        "fn calculate(values: &[i64]) -> i64 {{\n    let mut total = 0;",
        "    total = total * {0} + values[{0}] - values[{0} + 1];",
        "    total\n}}",
    ),
    "cpp": (
        "hpp",
        "#include <package_{0}/module/section.hpp>",
        "constexpr int marker[3] = {{1, 2, 3}};",
        "inline bool marker(bool value) {{ return !value; }}",
        "long calculate(const long* values) {{\n    long total = 0;",
        "    total = total * {0} + values[{0}] - values[{0} + 1];",
        "    return total;\n}}",
    ),
    "cs": (
        "cs",
        "using Package{0}.Module.Section;",
        "namespace MarkerFirst {{ enum Marker {{ One, Two, Three }} }}",
        "namespace MarkerSecond {{ interface IMarker {{ void Mark(); }} }}",
        "static class Calculator\n{{\n    static long Calculate(long[] values)\n    {{\n"
        "        long total = 0;",
        "        total = total * {0} + values[{0}] - values[{0} + 1];",
        "        return total;\n    }}\n}}",
    ),
}


def _copy(language: str, separator: int) -> str:
    """A file with the shared import block and function, around one of two separators."""
    line, opening, statement, closing = (_LANGUAGES[language][index] for index in (1, 4, 5, 6))
    imports = "\n".join(line.format(index) for index in range(_IMPORT_LINES))
    body = "\n".join(statement.format(index) for index in range(_STATEMENTS))
    marker = _LANGUAGES[language][separator].format()
    return f"{imports}\n\n{marker}\n\n{opening.format()}\n{body}\n{closing.format()}\n"


@pytest.fixture(scope="module", params=sorted(_LANGUAGES))
def scanned(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> list[dict[str, Any]]:
    """One real scan per language of two copies placed in different packages."""
    language = str(request.param)
    root = tmp_path_factory.mktemp(language)
    paths = tuple(
        f"src/{language}/{package}/source.{_LANGUAGES[language][0]}"
        for package in ("first", "second")
    )
    for relative, separator in zip(paths, (2, 3), strict=True):
        (root / relative).parent.mkdir(parents=True)
        (root / relative).write_text(_copy(language, separator), encoding="utf-8")
    output = root / "reports"
    output.mkdir()
    entries, _summary = scan_language(root, output, selected_tools(_REPOSITORY), language, paths)
    return list(entries)


def _starts(entries: list[dict[str, Any]]) -> list[int]:
    return [site["start"] for entry in entries for site in entry["site_spans"]]


def test_should_report_copied_function_when_import_blocks_are_not_reported(
    scanned: list[dict[str, Any]],
) -> None:
    # Given: Two files in different packages sharing a function of real code.
    # When: The pinned scanners and the gate's filters have read them.
    starts = _starts(scanned)
    # Then: The copied function, after the import block and separator, is still reported.
    assert any(start > _IMPORT_LINES for start in starts)


def test_should_not_report_import_block_when_two_files_share_it(
    scanned: list[dict[str, Any]],
) -> None:
    # Given: The same two files also share an import block of more than 75 tokens.
    # When: The pinned scanners and the gate's filters have read them.
    starts = _starts(scanned)
    # Then: No reported occurrence starts inside the import block.
    assert not [start for start in starts if start <= _IMPORT_LINES]


def test_should_keep_exception_when_recorded_copies_move_within_their_packages() -> None:
    # Given: The registered control: a shared import block, a recorded function whose two
    # copies then moved to new folders inside their packages, and a function recorded as debt.
    # When: The gate's own command line compares it with its base commit.
    control = gate_controls.run_control(_REPOSITORY)
    # Then: The exception still matches, the debt is excused here and the import block is
    # dropped, so nothing fails.
    assert control == gate_controls.CONTROL_ID


def test_should_fail_recorded_debt_when_the_control_is_checked_before_the_push(
    tmp_path: Path,
) -> None:
    # Given: The registered control, whose tree holds a function recorded as debt.
    # When: The gate's own command line checks the whole snapshot before the push.
    reported = gate_controls.run_mutation(_REPOSITORY, "DUPLICATION_DEBT_BEFORE_PUSH", tmp_path)
    # Then: The debt fails there, while the approved exception still passes.
    assert reported == "DUPLICATION_DEBT_BEFORE_PUSH"


@pytest.mark.parametrize(
    "mutation_id",
    (
        pytest.param("DUPLICATION_COPIED_CODE", id="copied-code-after-import-block"),
        pytest.param("DUPLICATION_EXCEPTION_NEW_PACKAGE", id="recorded-text-in-third-package"),
        pytest.param("DUPLICATION_EXCEPTION_EDITED", id="recorded-text-edited"),
    ),
)
def test_should_report_change_when_it_sits_beside_the_registered_control(
    tmp_path: Path, mutation_id: str
) -> None:
    # Given: The registered control with one adjacent change.
    # When: The gate's own command line compares it with its base commit.
    reported = gate_controls.run_mutation(_REPOSITORY, mutation_id, tmp_path)
    # Then: The gate reports that change instead of excusing it.
    assert reported == mutation_id
