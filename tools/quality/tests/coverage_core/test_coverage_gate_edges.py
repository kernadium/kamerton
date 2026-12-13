"""Direct edge tests for COV-001 census and integer report evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import kamerton_quality.coverage_core.coverage_gate as subject
import pytest
from kamerton_quality.coverage_core.coverage_gate import (
    CensusFile,
    CoverageCounts,
    CoverageError,
    PythonRawReports,
    canonical_json_bytes,
    census_document,
    evaluate_raw_report,
    require_command_exit,
    sha256_bytes,
    write_census,
)


def _source(
    tmp_path: Path, content: str = "value = 1\n", relative: str = "source.py"
) -> CensusFile:
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    raw = path.read_bytes()
    return CensusFile(relative, len(raw), sha256_bytes(raw), "shared")


def _summary(
    covered_lines: int = 9,
    statements: int = 10,
    covered_branches: int = 0,
    branches: int = 0,
) -> dict[str, object]:
    return {
        "covered_branches": covered_branches,
        "covered_lines": covered_lines,
        "excluded_lines": 0,
        "num_branches": branches,
        "num_statements": statements,
    }


def _both(report: dict[str, object]) -> PythonRawReports:
    return PythonRawReports(report, report)


def _raw(path: str = "source.py", summary: object | None = None) -> dict[str, object]:
    return {
        "files": {
            path: {
                "excluded_lines": [],
                "summary": _summary() if summary is None else summary,
            }
        },
        "meta": {"branch_coverage": True, "version": "7.18.0"},
    }


@pytest.mark.parametrize(
    ("value", "helper", "label"),
    (
        ([], subject._mapping, "object"),
        ({1: "value"}, subject._mapping, "object-keys"),
        ("value", subject._string_array, "array"),
        (["value", 1], subject._string_array, "array-item"),
    ),
    ids=("non-object", "non-string-key", "non-array", "non-string-item"),
)
def test_should_reject_value_when_coverage_shape_is_invalid(
    value: object,
    helper: object,
    label: str,
) -> None:
    # Given: a malformed value and the shape helper responsible for its field
    operation = helper
    assert callable(operation)
    # When: the helper validates the coverage value
    with pytest.raises(CoverageError, match="COV001_INVALID_INPUT"):
        # Then: invalid object or string-array shape is rejected
        operation(value, label)


@pytest.mark.parametrize(
    "path",
    ("/absolute", "parent/../escape", "double//slash"),
    ids=("absolute", "parent", "noncanonical"),
)
def test_should_reject_path_when_coverage_path_is_not_contained(path: str) -> None:
    # Given: an absolute, escaping, or noncanonical coverage path
    candidate = path
    # When: repository containment is required
    with pytest.raises(CoverageError, match="COV001_UNCLASSIFIED_SOURCE"):
        # Then: the path is rejected as unclassified
        subject._contained_relative(candidate)


def test_should_reject_root_when_python_source_root_is_missing(tmp_path: Path) -> None:
    # Given: a configured Python production root that does not exist
    roots = ("missing",)
    # When: regular Python source files are enumerated
    with pytest.raises(CoverageError, match="COV001_MISSING_SOURCE_REPORT"):
        # Then: the missing source root is rejected
        subject._regular_python_files(tmp_path, roots)


def test_should_ignore_leaf_when_python_source_is_symlink(tmp_path: Path) -> None:
    # Given: a Python-looking symlink to a non-Python target
    root = tmp_path / "source"
    root.mkdir()
    target = root / "target.txt"
    target.write_text("value", encoding="utf-8")
    (root / "alias.py").symlink_to(target)
    # When: regular Python source files are enumerated
    files = subject._regular_python_files(tmp_path, ("source",))
    # Then: the symlink leaf is excluded from the census
    assert files == ()


def test_should_reject_file_when_python_source_is_unclassified(tmp_path: Path) -> None:
    # Given: a repository Python file outside all production and test roots
    (tmp_path / "rogue.py").write_text("value = 1\n", encoding="utf-8")
    # When: repository Python files are classified
    with pytest.raises(CoverageError, match="COV001_UNCLASSIFIED_SOURCE"):
        # Then: the unowned source is rejected
        subject._classify_repository_python(tmp_path, (), ())


def test_should_reject_file_when_repository_python_is_symlink(tmp_path: Path) -> None:
    # Given: a repository Python path implemented as a symlink
    target = tmp_path / "target.txt"
    target.write_text("value", encoding="utf-8")
    (tmp_path / "rogue.py").symlink_to(target)
    # When: repository Python files are classified
    with pytest.raises(CoverageError, match="Python symlink"):
        # Then: the symlink is rejected despite an unrelated ignored-root configuration
        subject._classify_repository_python(tmp_path, (), ("ignored",))


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("covered_lines", True),
        ("num_statements", -1),
        ("covered_branches", "one"),
    ),
    ids=("boolean", "negative", "non-integer"),
)
def test_should_reject_count_when_raw_summary_integer_is_invalid(field: str, value: object) -> None:
    # Given: a raw summary containing a boolean, negative, or noninteger count
    summary: dict[str, object] = _summary()
    summary[field] = value
    # When: coverage counts are decoded
    with pytest.raises(CoverageError, match="COV001_BRANCH_DATA_MISSING"):
        # Then: the malformed integer evidence is rejected
        subject._coverage_counts({"excluded_lines": [], "summary": summary})


def test_should_reject_summary_when_required_branch_count_is_missing() -> None:
    # Given: a raw summary missing its required total branch count
    summary = _summary()
    del summary["num_branches"]
    # When: coverage counts are decoded
    with pytest.raises(CoverageError, match="statement or branch count is absent"):
        # Then: absent branch data is rejected
        subject._coverage_counts({"excluded_lines": [], "summary": summary})


def test_should_reject_summary_when_covered_units_exceed_total() -> None:
    # Given: a raw summary whose covered lines exceed total statements
    summary = _summary(covered_lines=11)
    # When: coverage counts are decoded
    with pytest.raises(CoverageError, match="covered units exceed total"):
        # Then: impossible covered-unit totals are rejected
        subject._coverage_counts({"excluded_lines": [], "summary": summary})


@pytest.mark.parametrize(
    "raw_file",
    (
        {"excluded_lines": [1], "summary": _summary()},
        {"excluded_lines": [], "summary": {**_summary(), "excluded_lines": 1}},
    ),
    ids=("file-exclusion", "summary-exclusion"),
)
def test_should_reject_report_when_unbound_exclusion_is_present(
    raw_file: dict[str, object],
) -> None:
    # Given: a raw file or summary containing an unbound exclusion count
    report = raw_file
    # When: coverage counts are decoded
    with pytest.raises(CoverageError, match="COV001_UNBOUND_EXCLUSION"):
        # Then: the unapproved exclusion is rejected
        subject._coverage_counts(report)


def test_should_add_counts_when_multiple_files_are_aggregated() -> None:
    # Given: coverage counts from two source partitions
    left = CoverageCounts(1, 2, 3, 4)
    right = CoverageCounts(5, 6, 7, 8)
    # When: the partitions are aggregated
    result = left + right
    # Then: every statement and branch count is added exactly
    assert result == CoverageCounts(6, 8, 10, 12)


def test_should_raise_custom_rule_when_threshold_denominator_is_empty() -> None:
    # Given: empty coverage counts and a caller-supplied denominator rule
    counts = CoverageCounts(0, 0, 0, 0)
    # When: threshold evaluation encounters the empty denominator
    with pytest.raises(CoverageError, match="CUSTOM_EMPTY"):
        # Then: the caller-supplied rule identifies the failure
        subject.passes_threshold(counts, 8000, "CUSTOM_EMPTY")


def test_should_reject_command_when_observed_exit_differs() -> None:
    # Given: a command exit that differs from its expected success code
    observed_exit = 7
    # When: command completion is validated
    with pytest.raises(CoverageError, match="COV001_COMMAND_FAILED"):
        # Then: the failed command is rejected
        require_command_exit("quality", observed_exit, 0)


def test_should_accept_command_when_observed_exit_matches() -> None:
    # Given: a command exit matching its expected success code
    observed_exit = 0
    # When: command completion is validated
    require_command_exit("quality", observed_exit, 0)
    # Then: the matching exit is accepted
    assert observed_exit == 0


@pytest.mark.parametrize(
    ("meta", "message"),
    (
        ({"branch_coverage": True, "version": "0.0"}, "COV001_TOOL_VERSION"),
        ({"branch_coverage": True, "version": "7.15.2"}, "COV001_TOOL_VERSION"),
        ({"branch_coverage": False, "version": "7.18.0"}, "COV001_BRANCH_DATA_MISSING"),
    ),
    ids=("version", "prior-version-7.15.2", "branch-disabled"),
)
def test_should_reject_report_when_coverage_metadata_differs(
    tmp_path: Path,
    meta: dict[str, object],
    message: str,
) -> None:
    # Given: a raw report with an unpinned tool version or disabled branch data
    census = _source(tmp_path)
    report = _raw()
    report["meta"] = meta
    # When: the raw report metadata is evaluated
    with pytest.raises(CoverageError, match=message):
        # Then: the incompatible coverage metadata is rejected
        evaluate_raw_report(tmp_path, _both(report), (census,), ())


def test_should_reject_report_when_source_census_differs(tmp_path: Path) -> None:
    # Given: a source census and a report naming a different file
    census = _source(tmp_path)
    report = _raw("different.py")
    # When: the raw report is matched to the census
    with pytest.raises(CoverageError, match="COV001_MISSING_SOURCE_REPORT"):
        # Then: the missing censused source report is rejected
        evaluate_raw_report(tmp_path, _both(report), (census,), ())


@pytest.mark.parametrize(
    ("content", "message"),
    (
        ("value = 1  # pragma: no cover\n", "COV001_SOURCE_PRAGMA"),
        ("value = (\n", "COV001_INVALID_INPUT"),
    ),
    ids=("coverage-pragma", "incomplete-token-stream"),
)
def test_should_reject_report_when_source_text_violates_coverage_contract(
    tmp_path: Path,
    content: str,
    message: str,
) -> None:
    # Given: source text containing a coverage pragma or invalid token stream
    census = _source(tmp_path, content)
    # When: the source is evaluated with its raw report
    with pytest.raises(CoverageError, match=message):
        # Then: the source-level coverage contract violation is rejected
        evaluate_raw_report(tmp_path, _both(_raw()), (census,), ())


def test_should_ignore_pragma_text_when_it_is_inside_string(tmp_path: Path) -> None:
    # Given: source containing coverage-pragma text only inside a string literal
    census = _source(tmp_path, 'value = "pragma: no cover"\n')
    # When: the source and report are evaluated
    result = evaluate_raw_report(tmp_path, _both(_raw()), (census,), ())
    # Then: inert pragma text does not prevent coverage acceptance
    assert result["status"] == "passed"


def test_should_reject_report_when_source_owner_is_not_admitted(tmp_path: Path) -> None:
    # Given: a censused source assigned to an unadmitted owner
    source = _source(tmp_path)
    census = CensusFile(source.path, source.byte_count, source.sha256, "future")
    # When: the owned report is evaluated
    with pytest.raises(CoverageError, match="COV001_UNCLASSIFIED_SOURCE"):
        # Then: the unknown owner is rejected as unclassified
        evaluate_raw_report(tmp_path, _both(_raw()), (census,), ())


def test_should_reject_report_when_registered_engine_has_no_owned_source(tmp_path: Path) -> None:
    # Given: shared source coverage and a registered engine without owned source
    census = _source(tmp_path)
    # When: engine-floor coverage is evaluated
    with pytest.raises(CoverageError, match="COV001_ENGINE_REPORT_MISSING"):
        # Then: the missing engine-owned denominator is rejected
        evaluate_raw_report(tmp_path, _both(_raw()), (census,), ("engine",))


@pytest.mark.parametrize(
    ("covered", "engine_status", "aggregate_status"),
    ((9, "passed", "passed"), (7, "failed", "failed")),
    ids=("passes", "fails"),
)
def test_should_report_engine_floor_when_engine_source_is_measured(
    tmp_path: Path,
    covered: int,
    engine_status: str,
    aggregate_status: str,
) -> None:
    # Given: engine-owned source measured above or below its protected floor
    source = _source(tmp_path)
    census = CensusFile(source.path, source.byte_count, source.sha256, "engine:engine")
    report = _raw(summary=_summary(covered_lines=covered))
    # When: the engine report is evaluated
    result = evaluate_raw_report(tmp_path, _both(report), (census,), ("engine",))
    # Then: engine-floor and aggregate statuses reflect the exact coverage
    assert result["engine_floor_status"] == engine_status
    assert result["status"] == aggregate_status


def test_should_emit_explicit_empty_engine_state_when_registry_is_empty(tmp_path: Path) -> None:
    # Given: shared source coverage with an empty engine registry
    census = _source(tmp_path)
    # When: the raw report is evaluated
    result = evaluate_raw_report(tmp_path, _both(_raw()), (census,), ())
    # Then: the report records an explicit not-applicable engine state
    assert result["engine_floor_status"] == "not_applicable_empty_registry"
    assert result["engines"] == []


def test_should_pass_when_canonical_reference_is_exactly_at_protected_floor(
    tmp_path: Path,
) -> None:
    # Given: canonical-reference coverage exactly at its protected subfloor
    relative = f"{subject.CANONICAL_REFERENCE_SOURCE_ROOT}/source.py"
    census = _source(tmp_path, relative=relative)
    report = _raw(relative, _summary(covered_lines=9834, statements=10000))
    # When: protected source coverage is evaluated
    result = evaluate_raw_report(tmp_path, _both(report), (census,), ())
    # Then: the canonical-reference subfloor passes
    protected = result["protected_source_subfloors"]
    assert isinstance(protected, list)
    assert protected[0]["status"] == "passed"


def test_should_fire_when_canonical_reference_is_one_basis_point_below_floor(
    tmp_path: Path,
) -> None:
    # Given: canonical-reference coverage one basis point below its subfloor
    relative = f"{subject.CANONICAL_REFERENCE_SOURCE_ROOT}/source.py"
    census = _source(tmp_path, relative=relative)
    report = _raw(relative, _summary(covered_lines=9833, statements=10000))
    # When: protected source coverage is evaluated
    with pytest.raises(CoverageError, match="COV001_CANONICAL_REFERENCE_BELOW"):
        # Then: the canonical-reference subfloor failure is reported
        evaluate_raw_report(tmp_path, _both(report), (census,), ())


def test_should_not_apply_canonical_floor_when_path_only_shares_textual_prefix(
    tmp_path: Path,
) -> None:
    # Given: source whose path only textually prefixes the canonical root name
    relative = f"{subject.CANONICAL_REFERENCE_SOURCE_ROOT}_other/source.py"
    census = _source(tmp_path, relative=relative)
    report = _raw(relative, _summary(covered_lines=900, statements=1000))
    # When: protected source coverage is evaluated
    result = evaluate_raw_report(tmp_path, _both(report), (census,), ())
    # Then: the unrelated path receives no canonical-reference subfloor
    assert result["status"] == "passed"
    assert result["protected_source_subfloors"] == []


def test_should_write_canonical_census_when_inputs_are_bound(tmp_path: Path) -> None:
    # Given: a bound source entry and destination for the coverage census
    source = _source(tmp_path)
    destination = tmp_path / "build" / "census.json"
    # When: the census is serialized and reloaded
    write_census(destination, "input-digest", {"source": "digest"}, (source,), ())
    document = json.loads(destination.read_bytes())
    # Then: production entries and bytes use canonical representation
    assert document["production"] == census_document((source,))
    assert destination.read_bytes() == canonical_json_bytes(document)
