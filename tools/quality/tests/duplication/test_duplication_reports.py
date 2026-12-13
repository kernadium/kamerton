"""Clone report, site union and occurrence-ratchet behavior controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from kamerton_quality.duplication import CPD_PROCESSING_ERRORS
from kamerton_quality.duplication_rules.duplication_comparison import _span_covered
from kamerton_quality.duplication_rules.duplication_reports import (
    EXCEPTIONS_PATH,
    CloneSite,
    DuplicationError,
    applicable_processing_errors,
    changed_clone_growth,
    cpd_groups,
    fingerprint,
    jscpd_groups,
    occurrence_entries,
    scanner_token_counts,
    union_groups,
)
from kamerton_quality.duplication_rules.duplication_tools import PMD_VERSION

_SHA256_LENGTH = 64


def _sources(root: Path) -> tuple[CloneSite, CloneSite, CloneSite]:
    paths = ("canonical-reference/first.py", "tools/second.py", "src/python/third.py")
    for relative in paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "def calculate(values):\n    return values[0] + values[1]\n", encoding="utf-8"
        )
    first, second, third = (CloneSite(path, 1, 2) for path in paths)
    return first, second, third


def _jscpd(root: Path, sites: tuple[CloneSite, CloneSite]) -> dict[str, Any]:
    def location(site: CloneSite) -> dict[str, object]:
        return {
            "name": str(root / site.path),
            "startLoc": {"line": site.start, "column": site.start_column},
            "endLoc": {"line": site.end, "column": site.end_column},
        }

    return {
        "statistics": {
            "total": {"sources": len({site.path for site in sites})},
            "formats": {"python": {}},
        },
        "duplicates": [
            {
                "format": "python",
                "kind": "exact",
                "tokens": 75,
                "firstFile": location(sites[0]),
                "secondFile": location(sites[1]),
            }
        ],
    }


def test_should_union_occurrences_when_tools_repeat_cross_area_pairs(tmp_path: Path) -> None:
    # Given: Two tools reporting the same pair and a connected third occurrence.
    first, second, third = _sources(tmp_path)
    groups = (frozenset((first, second)), frozenset((first, second)), frozenset((second, third)))
    # When: Actual sites are unioned and fingerprinted.
    entries = occurrence_entries(tmp_path, "python", union_groups(groups))
    # Then: Three physical copies count once each, including the cross-area copy.
    assert entries[0]["occurrences"] == len((first, second, third))
    assert entries[0]["site_occurrences"] == {site.path: 1 for site in (first, second, third)}
    assert {(site["path"], site["start"], site["end"]) for site in entries[0]["site_spans"]} == {
        (site.path, site.start, site.end) for site in (first, second, third)
    }
    assert len(entries[0]["fingerprint"]) == _SHA256_LENGTH


def test_should_reject_growth_when_known_clone_gains_one_occurrence(tmp_path: Path) -> None:
    # Given: a real before pair and a current third copy of the same runtime fingerprint.
    first, second, third = _sources(tmp_path)
    prior = occurrence_entries(tmp_path, "python", (frozenset((first, second)),))
    actual = occurrence_entries(tmp_path, "python", (frozenset((first, second, third)),))
    # When: a gained occurrence intersects actual added/modified current lines.
    residue = changed_clone_growth(actual, prior, {third.path: ((1, 2),)})
    # Then: N to N+1 is rejected, while the unchanged pair passes.
    assert residue
    assert all(
        guidance in residue[0] for guidance in ("Why:", "Fix:", "Exception route:", EXCEPTIONS_PATH)
    )
    assert changed_clone_growth(prior, prior, {first.path: ((1, 2),)}) == ()


def test_should_reject_gained_copy_even_when_an_unrelated_group_is_deleted(tmp_path: Path) -> None:
    # Given: two prior groups with distinct runtime bodies, not a pool of clone allowances.
    first, second, third = _sources(tmp_path)
    unrelated = tuple(CloneSite(f"tools/unrelated_{index}.py", 1, 2) for index in range(2))
    for site in unrelated:
        (tmp_path / site.path).write_text("def different():\n    return 999\n", encoding="utf-8")
    prior = occurrence_entries(
        tmp_path, "python", (frozenset((first, second)), frozenset(unrelated))
    )
    actual = occurrence_entries(tmp_path, "python", (frozenset((first, second, third)),))
    # When: the current group is compared to its own prior fingerprint count.
    # Then: a smaller overall total cannot conceal the changed group's added copy.
    assert changed_clone_growth(actual, prior, {third.path: ((1, 2),)})


@pytest.mark.parametrize(
    ("interval", "reject"),
    (((2, 2), True), ((3, 3), False)),
    ids=("inclusive-last-source-line", "outside-source-span"),
)
def test_should_require_changed_line_intersection_when_clone_multiplicity_grows(
    tmp_path: Path, interval: tuple[int, int], reject: bool
) -> None:
    # Given: one gained occurrence with a changed interval at or outside its source span.
    first, second, third = _sources(tmp_path)
    prior = occurrence_entries(tmp_path, "python", (frozenset((first, second)),))
    actual = occurrence_entries(tmp_path, "python", (frozenset((first, second, third)),))
    # When: the changed-line rule intersects actual current scanner locations.
    residue = changed_clone_growth(actual, prior, {third.path: (interval,)})
    # Then: only changed lines are enforced; the full current occurrence report stays intact.
    assert bool(residue) is reject
    assert actual[0]["occurrences"] == len((first, second, third))


def test_should_reject_newly_keyed_copies_when_both_existing_bodies_change(tmp_path: Path) -> None:
    # Given: two previously duplicated bodies, both edited into a new common body.
    first, second, _third = _sources(tmp_path)
    groups = (frozenset((first, second)),)
    prior = occurrence_entries(tmp_path, "python", groups)
    for site in (first, second):
        path = tmp_path / site.path
        path.write_text(path.read_text(encoding="utf-8").replace(" + ", " - "), encoding="utf-8")
    actual = occurrence_entries(tmp_path, "python", groups)
    # When: the current bodies have a new fingerprint in modified source lines.
    # Then: absent the separate same-site diff proof, a new fingerprint still fails.
    assert changed_clone_growth(actual, prior, {first.path: ((2, 2),), second.path: ((2, 2),)})


def test_should_reject_added_same_file_spans_when_another_physical_copy_is_added(
    tmp_path: Path,
) -> None:
    # Given: two physical copies in the same file and an added third span.
    first, _second, _third = _sources(tmp_path)
    path = tmp_path / first.path
    original = path.read_text(encoding="utf-8")
    second, third = CloneSite(first.path, 3, 4), CloneSite(first.path, 5, 6)
    path.write_text(original * 2, encoding="utf-8")
    prior = occurrence_entries(tmp_path, "python", (frozenset((first, second)),))
    path.write_text(original * 3, encoding="utf-8")
    actual = occurrence_entries(tmp_path, "python", (frozenset((first, second, third)),))
    # When: the third actual span intersects the newly added source lines.
    # Then: counting by path cannot collapse the gained physical copy.
    assert changed_clone_growth(actual, prior, {first.path: ((5, 6),)})


def test_should_preserve_same_file_copies_when_occurrences_share_a_path(tmp_path: Path) -> None:
    # Given: Two identical bodies at distinct spans in one file.
    first, second, _third = _sources(tmp_path)
    path = tmp_path / first.path
    path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")
    later = CloneSite(first.path, 3, 4)
    # When: Same-file and cross-file sites are counted.
    entries = occurrence_entries(tmp_path, "python", (frozenset((first, later, second)),))
    # Then: The repeated path carries both occurrences rather than collapsing them.
    assert entries[0]["site_occurrences"][first.path] == len((first, later))


def test_should_preserve_directives_when_reported_clone_contains_only_cpp_includes(
    tmp_path: Path,
) -> None:
    # Given: Tool-reported C++ source spans contain preprocessor directives, not comments.
    sites = tuple(CloneSite(path, 1, 2) for path in ("src/first.cpp", "tools/second.cpp"))
    first, second = sites
    for site in (first, second):
        path = tmp_path / site.path
        path.parent.mkdir(parents=True)
        path.write_text('#include "first.hpp"\n#include "second.hpp"\n', encoding="utf-8")
    # When: The thin ratchet hashes the exact reported source lines.
    entries = occurrence_entries(tmp_path, "cpp", (frozenset((first, second)),))
    # Then: Directive source remains nonempty and both reported occurrences are retained.
    assert entries[0]["occurrences"] == len((first, second))
    original = entries[0]["fingerprint"]
    (tmp_path / second.path).write_text(
        '#include "different.hpp"\n#include "second.hpp"\n', encoding="utf-8"
    )
    assert fingerprint(tmp_path, "cpp", second) != original


def test_should_preserve_multiplicity_when_same_line_occurrences_have_distinct_columns(
    tmp_path: Path,
) -> None:
    # Given: Official reports identify distinct same-line locations in a single source file.
    first, _second, _third = _sources(tmp_path)
    path = tmp_path / first.path
    path.write_text(
        "value_first = calculate(value); value_second = calculate(value);\n", encoding="utf-8"
    )
    sites = (CloneSite(first.path, 1, 1, 0, 30), CloneSite(first.path, 1, 1, 31, 61))
    document = _jscpd(tmp_path, sites)
    files = "".join(
        f'<file path="{path}" line="1" endline="1" '
        f'column="{site.start_column + 1}" endcolumn="{site.end_column + 1}"/>'
        for site in sites
    )
    primary_report = (
        f'<pmd-cpd xmlns="https://pmd-code.org/schema/cpd-report" pmdVersion="{PMD_VERSION}">'
        f'<file path="{path}" totalNumberOfTokens="75"/>'
        f'<duplication tokens="75">{files}</duplication></pmd-cpd>'
    ).encode()
    # When: CPD's 1-based and jscpd's 0-based column conventions are read faithfully.
    primary = cpd_groups(primary_report, tmp_path, {first.path})
    secondary = jscpd_groups(json.dumps(document).encode(), tmp_path, {first.path}, "python")
    entries = occurrence_entries(tmp_path, "python", union_groups((*primary, *secondary)))
    # Then: Matching reported coordinates deduplicate, but the two same-line spans remain.
    assert primary == secondary == (frozenset(sites),)
    assert entries[0]["site_occurrences"] == {first.path: len(sites)}
    path.write_text("é" + path.read_text(encoding="utf-8"), encoding="utf-8")
    unicode_primary = cpd_groups(primary_report, tmp_path, {first.path})
    unicode_secondary = jscpd_groups(
        json.dumps(document).encode(), tmp_path, {first.path}, "python"
    )
    assert {site.column_unit for site in unicode_primary[0]} == {"characters"}
    assert {site.column_unit for site in unicode_secondary[0]} == {"utf8_bytes"}
    assert len(union_groups((*unicode_primary, *unicode_secondary))) == len(sites)
    document["duplicates"][0]["firstFile"]["startLoc"]["column"] = -1
    with pytest.raises(DuplicationError, match="invalid clone start column"):
        jscpd_groups(json.dumps(document).encode(), tmp_path, {first.path}, "python")


def test_should_reject_new_variant_when_normalized_group_contains_renamed_source(
    tmp_path: Path,
) -> None:
    # Given: A CPD-normalized group with distinct raw identifier spelling.
    first, second, _third = _sources(tmp_path)
    (tmp_path / second.path).write_text(
        "def renamed(values):\n    return values[0] + values[1]\n", encoding="utf-8"
    )
    # When: real scanner groups contain new runtime fingerprints in changed lines.
    entries = occurrence_entries(tmp_path, "python", (frozenset((first, second)),))
    # Then: each unseen raw variant fails without acquiring credit from another language.
    assert len(
        changed_clone_growth(entries, (), {first.path: ((1, 2),), second.path: ((1, 2),)})
    ) == len((first, second))
    assert fingerprint(tmp_path, "python", first) != fingerprint(tmp_path, "mojo", first)


def test_should_read_reports_when_selected_source_sites_are_complete(tmp_path: Path) -> None:
    # Given: Current pinned-tool XML/JSON containing a selected two-site clone.
    first, second, _third = _sources(tmp_path)
    sites = (first, second)
    expected = {site.path for site in sites}
    files = "".join(
        f'<file path="{tmp_path / site.path}" totalNumberOfTokens="75"/>' for site in sites
    )
    clone = "".join(f'<file path="{tmp_path / site.path}" line="1" endline="2"/>' for site in sites)
    payload = (
        f'<pmd-cpd xmlns="https://pmd-code.org/schema/cpd-report" pmdVersion="{PMD_VERSION}">'
        f'{files}<duplication tokens="75">{clone}</duplication></pmd-cpd>'
    ).encode()
    # When: Both current reports are parsed.
    primary = cpd_groups(payload, tmp_path, expected)
    secondary = jscpd_groups(
        json.dumps(_jscpd(tmp_path, sites)).encode(), tmp_path, expected, "python"
    )
    # Then: The two real reports name the same physical occurrences.
    assert primary == secondary == (frozenset(sites),)
    entries = occurrence_entries(
        tmp_path, "python", primary, scanner_token_counts((*primary, *secondary))
    )
    assert entries[0]["tokens"] == {"cpd": 75, "jscpd": 75}
    with pytest.raises(DuplicationError, match="complete selected"):
        cpd_groups(payload, tmp_path, expected | {_third.path})


@pytest.mark.parametrize(
    "defect",
    ("renamed", "json-format", "sub-threshold", "outside"),
    ids=("renamed", "json-format", "sub-threshold", "outside"),
)
def test_should_reject_report_when_scanner_escapes_declared_contract(
    tmp_path: Path, defect: str
) -> None:
    # Given: A valid exact report with one concrete scanner contract mutation.
    first, second, _third = _sources(tmp_path)
    document = _jscpd(tmp_path, (first, second))
    record = document["duplicates"][0]
    if defect == "renamed":
        record["kind"] = "renamed"
    elif defect == "json-format":
        document["statistics"]["formats"] = {"json": {}}
    elif defect == "sub-threshold":
        record["tokens"] = 74
    else:
        record["firstFile"]["name"] = "/outside/source.py"
    # When: The changed report is interpreted.
    with pytest.raises(DuplicationError):
        # Then: Non-exact, non-source, sub-threshold and out-of-root results fail closed.
        jscpd_groups(json.dumps(document).encode(), tmp_path, {first.path, second.path}, "python")


def test_should_reject_mirror_when_cpd_location_has_no_original_mapping(tmp_path: Path) -> None:
    # Given: A CPD report names an unbound private HIP filename mirror.
    first, second, _third = _sources(tmp_path)
    private = tmp_path / "reports/private.hip.cpp"
    files = (
        f'<file path="{private}" totalNumberOfTokens="75"/>'
        f'<file path="{tmp_path / second.path}" totalNumberOfTokens="75"/>'
    )
    payload = (
        f'<pmd-cpd xmlns="https://pmd-code.org/schema/cpd-report" pmdVersion="{PMD_VERSION}">'
        f"{files}</pmd-cpd>"
    ).encode()
    # When: The complete source census is authenticated without a matching alias.
    with pytest.raises(DuplicationError, match="file census differs"):
        # Then: Residual mirror paths fail instead of acquiring baseline credit.
        cpd_groups(payload, tmp_path, {first.path, second.path})


def _processing_error_report(root: Path, paths: set[str], errors: set[str]) -> bytes:
    namespace = "https://pmd-code.org/schema/cpd-report"
    document = ElementTree.Element(f"{{{namespace}}}pmd-cpd", pmdVersion=PMD_VERSION)
    for relative in sorted(paths):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('value = """\nretained report fixture\n"""\n', encoding="utf-8")
        if relative in errors:
            ElementTree.SubElement(
                document,
                f"{{{namespace}}}error",
                filename=str(path),
                msg=(
                    f"LexException: Lexical error in file '{path}'"
                    + (
                        " at line 1, column 12: token recognition error at: '\"\\n'"
                        if path.suffix == ".cs"
                        else ""
                    )
                ),
            )
        else:
            ElementTree.SubElement(
                document, f"{{{namespace}}}file", path=str(path), totalNumberOfTokens="0"
            )
    return ElementTree.tostring(document)


@pytest.mark.parametrize(
    "defect",
    ("none", "unlisted", "missing", "non-lexical", "other-lexical", "wrong-source"),
    ids=(
        "exact-set",
        "unlisted-unreadable",
        "listed-file-readable",
        "other-processing-error",
        "other-error-same-listed-file",
        "raw-delimiter-absent",
    ),
)
def test_should_enforce_exact_exception_set_when_cpd_reports_processing_errors(
    tmp_path: Path, defect: str
) -> None:
    # Given: The exact approved names and one concrete processing-report mutation.
    approved = frozenset().union(*CPD_PROCESSING_ERRORS.values())
    paths = set(approved)
    errors = set(approved)
    if defect == "unlisted":
        paths.add("src/dotnet/UnapprovedRawString.cs")
        errors.add("src/dotnet/UnapprovedRawString.cs")
    elif defect == "missing":
        errors.remove(sorted(approved)[0])
    payload = _processing_error_report(tmp_path, paths, errors)
    if defect == "non-lexical":
        payload = payload.replace(b"LexException: Lexical error", b"IOException: Read error")
    elif defect == "other-lexical":
        payload = payload.replace(b"token recognition error at:", b"different lexer error at:", 1)
    elif defect == "wrong-source":
        (tmp_path / sorted(approved)[0]).write_text("ordinary readable source\n", encoding="utf-8")
    # When: Complete census and lexical processing errors are authenticated independently.
    if defect == "none":
        result = cpd_groups(payload, tmp_path, paths, approved_errors=approved)
        # Then: Only the exact named lexical failures are accepted, without inventing clones.
        assert result == ()
    else:
        with pytest.raises(DuplicationError, match="processing error"):
            cpd_groups(payload, tmp_path, paths, approved_errors=approved)


def test_should_accept_readable_former_exception_when_cpd_reports_the_complete_token_census(
    tmp_path: Path,
) -> None:
    # Given: a named former raw-string file, now readable and present in the CPD file census.
    path = "src/dotnet/Kamerton.Educational.Tests/Runner/RunnerTests.cs"
    payload = _processing_error_report(tmp_path, {path}, set())
    (tmp_path / path).write_text("class Readable {}\n", encoding="utf-8")
    # When: applicability and exact report validation use this tree's own bytes.
    approved = applicable_processing_errors(tmp_path, "cs", {path}, CPD_PROCESSING_ERRORS["cs"])
    result = cpd_groups(payload, tmp_path, {path}, approved_errors=approved)
    # Then: successful parsing is required, not treated as a missing historical exception.
    assert approved == frozenset() and result == ()


@pytest.mark.parametrize(
    "same_lines",
    (False, True),
    ids=("strict-interior-different-units", "equal-boundary-different-units"),
)
def test_should_compare_columns_only_at_equal_lines_when_detector_units_differ(
    same_lines: bool,
) -> None:
    # Given: one CPD span and a jscpd span whose column scales cannot be compared.
    inner = {
        "path": "tools/control.cs",
        "start": 10,
        "end": 20,
        "start_column": 4,
        "end_column": 8,
        "column_unit": "characters",
    }
    outer = {
        "path": "tools/control.cs",
        "start": 10 if same_lines else 1,
        "end": 20 if same_lines else 30,
        "start_column": 1,
        "end_column": 100,
        "column_unit": "utf8_bytes",
    }
    # When: the existing containment proof uses line bounds before column coordinates.
    covered = _span_covered(inner, outer)
    # Then: strict interior is proved by lines alone; equal-line unknown columns refuse.
    assert covered is (not same_lines)
