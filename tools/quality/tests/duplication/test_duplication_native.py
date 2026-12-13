"""Actual pinned scanner admission controls for every declared source format."""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree

import pytest
from kamerton_quality import duplication
from kamerton_quality.duplication import scan_language
from kamerton_quality.duplication_rules.duplication_filters import test_bounds as source_test_bounds
from kamerton_quality.duplication_rules.duplication_tools import selected_tools

_ARITHMETIC_STATEMENTS = 24


def _source(language: str) -> str:
    lines = [
        f"result = result + values[{index}] * values[{index + 1}]"
        for index in range(_ARITHMETIC_STATEMENTS)
    ]
    if language == "python":
        return (
            "def calculate(values):\n    result = 0\n"
            + "\n".join("    " + line for line in lines)
            + "\n    return result\n"
        )
    if language == "mojo":
        return (
            "fn calculate(values: List[Int]) -> Int:\n    var result = 0\n"
            + "\n".join("    " + line for line in lines)
            + "\n    return result\n"
        )
    if language == "julia":
        return (
            "function calculate(values)\n    result = 0\n"
            + "\n".join("    " + line for line in lines)
            + "\n    return result\nend\n"
        )
    if language == "rust":
        opening = "fn calculate(values: &[i32]) -> i32 {\n    let mut result = 0;\n"
        ending = "\n    result\n}\n"
    elif language == "cpp":
        opening = "int calculate(const int* values) {\n    int result = 0;\n"
        ending = "\n    return result;\n}\n"
    else:
        opening = (
            "class Calculator {\n public static int calculate(int[] values) {\n"
            "    int result = 0;\n"
        )
        ending = "\n    return result;\n }\n}\n"
    return opening + "\n".join("    " + line + ";" for line in lines) + ending


@pytest.mark.parametrize(
    ("language", "extension"),
    (
        ("python", "py"),
        ("cs", "cs"),
        ("rust", "rs"),
        ("cpp", "hpp"),
        ("cpp", "hip"),
        ("julia", "jl"),
        ("mojo", "mojo"),
    ),
    ids=("python", "csharp", "rust", "cpp-header", "cpp-hip", "julia", "mojo"),
)
def test_should_detect_cross_area_clone_when_native_source_format_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, extension: str
) -> None:
    # Given: Two actual source copies in separate project areas and the pinned local tools.
    repository = Path(__file__).resolve().parents[4]
    tools = selected_tools(repository)
    paths = (f"canonical-reference/first.{extension}", f"src/second.{extension}")
    # This isolated planted census contains none of the twelve global source exceptions.
    assert not set(paths).intersection(duplication.CPD_PROCESSING_ERRORS.get(language, ()))
    monkeypatch.setattr(duplication, "CPD_PROCESSING_ERRORS", {})
    for relative in paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.write_text(_source(language), encoding="utf-8")
    output = tmp_path / "reports"
    output.mkdir()
    # When: One primary and one secondary invocation scan all same-language areas.
    entries, summary = scan_language(tmp_path, output, tools, language, paths)
    # Then: Native scanners prove clone detection and Mojo is explicitly exact-only.
    assert entries
    assert summary["jscpd_eligible_sources"] == len(paths)
    assert summary["jscpd"] == "exact_source_format_only"
    assert ("unsupported" in summary["cpd"]) == (language == "mojo")
    assert json.loads((output / f"{language}-jscpd/jscpd-report.json").read_bytes())["duplicates"]
    if language != "mojo":
        document = ElementTree.fromstring((output / f"{language}-cpd.xml").read_bytes())
        assert document.findall("{https://pmd-code.org/schema/cpd-report}duplication")
    assert all(
        not path.startswith("reports/") for entry in entries for path in entry["site_occurrences"]
    )


def test_should_pass_clean_hip_when_both_scanners_receive_original_bytes(tmp_path: Path) -> None:
    # Given: One sufficiently large, non-repeating HIP function and the pinned scanners.
    repository = Path(__file__).resolve().parents[4]
    source = (
        "int clean(const int* values) {\n int result = values[0];\n"
        " if (result < 0) { return -result; }\n"
        " for (int index = 1; index < 7; ++index) { result += values[index]; }\n"
        " while (result > 100) { result /= 2; }\n"
        " switch (result % 3) { case 0: return result + 4; case 1: return result * 2; }\n"
        " return result - values[9];\n}\n"
    )
    (tmp_path / "clean.hip").write_text(source, encoding="utf-8")
    output = tmp_path / "reports"
    output.mkdir()
    # When: HIP joins the one C++ primary scan and the direct source-format secondary scan.
    entries, summary = scan_language(
        tmp_path, output, selected_tools(repository), "cpp", ("clean.hip",)
    )
    # Then: Both tools scanned it, with no clone and no missing-source waiver.
    assert entries == ()
    assert summary["cpd"] == "complete_selected_census"
    assert summary["jscpd_eligible_sources"] == 1


def test_should_bind_julia_testset_when_native_parser_excludes_quoted_code(tmp_path: Path) -> None:
    # Given: A quoted fake testset and a real testset containing nested syntax.
    source = (
        'quoted = :(@testset "fake" begin\n value = 1\nend)\n'
        '@testset "real" begin\n if true\n  value = 1\n end\nend\n'
    )
    (tmp_path / "source.jl").write_text(source, encoding="utf-8")
    # When: Existing JuliaSyntax identities establish native test-only ranges.
    bounds = source_test_bounds(tmp_path, "julia", "source.jl")
    # Then: Only the real executable testset body is excluded.
    assert bounds == ((4, 8),)
