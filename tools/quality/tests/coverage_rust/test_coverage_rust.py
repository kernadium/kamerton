"""Rust source-census and LLVM JSON adapter contract tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.coverage_core.coverage_artifacts import sha256_bytes
from kamerton_quality.coverage_core.coverage_source import CensusFile
from kamerton_quality.coverage_rust import coverage_rust
from kamerton_quality.gate_registry import load_engine_ids
from kamerton_quality.source_ownership.source_ownership import load_source_ownership

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_CARGO_MANIFEST = _REPOSITORY_ROOT / "src/rust/Cargo.toml"


def _live_census() -> coverage_rust.RustCoverageCensus:
    engines = load_engine_ids(_REPOSITORY_ROOT / "spec/engines.json")
    ownership = load_source_ownership(_REPOSITORY_ROOT / "spec/source-ownership.json", engines)
    return coverage_rust.build_rust_census(_REPOSITORY_ROOT, ownership)


def _summary(
    *,
    lines_covered: int = 1,
    lines_count: int = 1,
    branches_covered: int = 0,
    branches_count: int = 0,
) -> dict[str, object]:
    return {
        "branches": {
            "count": branches_count,
            "covered": branches_covered,
            "notcovered": branches_count - branches_covered,
            "percent": 0.0,
        },
        "functions": {"count": 1, "covered": 1, "percent": 100.0},
        "instantiations": {"count": 1, "covered": 1, "percent": 100.0},
        "lines": {"count": lines_count, "covered": lines_covered, "percent": 100.0},
        "mcdc": {"count": 0, "covered": 0, "notcovered": 0, "percent": 0.0},
        "regions": {"count": 1, "covered": 1, "notcovered": 0, "percent": 100.0},
    }


def _raw_report(
    census: coverage_rust.RustCoverageCensus,
    manifest_path: Path = _CARGO_MANIFEST,
) -> dict[str, object]:
    files: list[dict[str, object]] = []
    line_total = 0
    branch_total = 0
    for index, source in enumerate(census.reportable):
        branches = 1 if index == 0 else 0
        files.append(
            {
                "filename": source.path.removeprefix("src/rust/"),
                "summary": _summary(
                    branches_covered=branches,
                    branches_count=branches,
                ),
            }
        )
        line_total += 1
        branch_total += branches
    return {
        "cargo_llvm_cov": {
            "manifest_path": str(manifest_path.resolve(strict=True)),
            "version": "0.9.0",
        },
        "data": [
            {
                "files": files,
                "functions": [],
                "totals": _summary(
                    lines_covered=line_total,
                    lines_count=line_total,
                    branches_covered=branch_total,
                    branches_count=branch_total,
                ),
            }
        ],
        "type": "llvm.coverage.json.export",
        "version": "3.1.0",
    }


def _parse(
    document: dict[str, object],
    census: coverage_rust.RustCoverageCensus,
    manifest_path: Path = _CARGO_MANIFEST,
) -> coverage_rust.RustCoverageReport:
    return coverage_rust.parse_llvm_report(document, census, manifest_path)


def _files(document: dict[str, object]) -> list[dict[str, object]]:
    data = cast(list[dict[str, object]], document["data"])
    return cast(list[dict[str, object]], data[0]["files"])


def _totals(document: dict[str, object]) -> dict[str, object]:
    data = cast(list[dict[str, object]], document["data"])
    return cast(dict[str, object], data[0]["totals"])


def test_should_normalize_exact_integer_counts_when_llvm_export_is_valid() -> None:
    # Given: a complete branch-capable LLVM export over the reportable Rust census
    census = _live_census()
    raw = _raw_report(census)
    # When: the pinned Rust adapter normalizes the export
    report = _parse(raw, census)
    # Then: exact lines and branches are summed without consuming percentages
    expected_statement_count = len(_files(raw))  # The fixture gives each raw file one hit line.
    assert expected_statement_count > 0
    assert report.counts.covered_statements == expected_statement_count
    assert report.counts.total_statements == expected_statement_count
    assert report.counts.covered_branches == 1
    assert report.counts.total_branches == 1
    assert tuple(item.source.path for item in report.files) == tuple(
        item.path for item in census.reportable
    )


def test_should_count_shared_wasm_mappings_once_when_feature_objects_share_one_export() -> None:
    # Given: one LLVM export containing the union of real native and auxiliary source mappings.
    census = _live_census()
    raw = _raw_report(census)
    report = _parse(raw, census)
    shared = [row for row in report.files if row.source.path.startswith("src/rust/wasm/src/")]
    assert {row.source.path for row in shared} == {
        "src/rust/wasm/src/lib.rs",
        "src/rust/wasm/src/exports.rs",
        "src/rust/wasm/src/bin/kamerton-memory.rs",
    }
    assert all(row.source.owner == "shared" for row in shared)
    # When: a per-feature summary combiner attempts to add another copy of a shared mapping.
    duplicate = next(row for row in _files(raw) if row["filename"] == "wasm/src/exports.rs")
    _files(raw).append(copy.deepcopy(duplicate))
    _files(raw).sort(key=lambda row: cast(str, row["filename"]))
    # Then: repeated shared mappings fail before arithmetic, never two engine denominators.
    with pytest.raises(coverage_rust.RustNondeterministicPathError):
        _parse(raw, census)


def test_should_preserve_rust_semantics_when_json_members_are_reordered(
    tmp_path: Path,
) -> None:
    # Given: one valid LLVM export serialized with insertion order and sorted object members.
    census = _live_census()
    document = _raw_report(census)
    first_path = tmp_path / "first.json"
    reordered_path = tmp_path / "reordered.json"
    first_path.write_bytes(json.dumps(document, separators=(",", ":")).encode())
    reordered_document = {key: document[key] for key in reversed(document)}
    reordered_path.write_bytes(json.dumps(reordered_document, separators=(",", ":")).encode())

    # When: both strict vendor documents pass the governed Rust adapter.
    first_raw, first_report = coverage_rust.load_llvm_report(first_path, census, _CARGO_MANIFEST)
    reordered_raw, reordered_report = coverage_rust.load_llvm_report(
        reordered_path, census, _CARGO_MANIFEST
    )

    # Then: raw order differs but the canonical line-and-branch projection is identical.
    assert first_raw != reordered_raw
    assert coverage_rust.semantic_llvm_report(first_report) == coverage_rust.semantic_llvm_report(
        reordered_report
    )


def test_should_ignore_region_variance_but_reject_line_variance_when_reports_are_projected() -> (
    None
):
    # Given: one valid export, a timing-dependent region delta, and a governed line delta.
    census = _live_census()
    baseline = _raw_report(census)
    region_variant = copy.deepcopy(baseline)
    region_summary = cast(dict[str, object], _files(region_variant)[0]["summary"])
    region_counts = cast(dict[str, object], region_summary["regions"])
    region_counts["covered"] = cast(int, region_counts["covered"]) + 1
    region_totals = cast(dict[str, object], _totals(region_variant)["regions"])
    region_totals["covered"] = cast(int, region_totals["covered"]) + 1
    line_variant = copy.deepcopy(baseline)
    line_summary = cast(dict[str, object], _files(line_variant)[0]["summary"])
    cast(dict[str, object], line_summary["lines"])["covered"] = 0
    line_totals = cast(dict[str, object], _totals(line_variant)["lines"])
    line_totals["covered"] = cast(int, line_totals["covered"]) - 1

    # When: each document is reduced by the existing governed semantic projection.
    baseline_semantic = coverage_rust.semantic_llvm_report(_parse(baseline, census))
    region_semantic = coverage_rust.semantic_llvm_report(_parse(region_variant, census))
    line_semantic = coverage_rust.semantic_llvm_report(_parse(line_variant, census))

    # Then: region-only timing variance is outside the contract; line changes are not.
    assert region_semantic == baseline_semantic
    assert line_semantic != baseline_semantic


def test_should_reject_llvm_json_when_duplicate_member_is_present(tmp_path: Path) -> None:
    # Given: an LLVM export with duplicate top-level data members.
    path = tmp_path / "duplicate.json"
    path.write_text('{"data":[],"data":[]}', encoding="utf-8")

    # When: the strict Rust adapter loads the vendor document.
    with pytest.raises(coverage_rust.RustBranchDataMissingError, match="strict JSON"):
        # Then: duplicate members fail before semantic projection.
        coverage_rust.load_llvm_report(path, _live_census(), _CARGO_MANIFEST)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        pytest.param("type", "foreign", id="type"),
        pytest.param("version", "3.0.0", id="version"),
    ),
)
def test_should_reject_export_when_llvm_identity_differs(field: str, value: str) -> None:
    # Given: a complete report carrying one foreign LLVM export identity
    census = _live_census()
    raw = _raw_report(census)
    raw[field] = value
    # When: the report is normalized
    with pytest.raises(
        coverage_rust.RustMissingSourceReportError,
        match="COV001_RUST_MISSING_SOURCE_REPORT",
    ):
        # Then: the strict export schema refuses an unsupported document identity
        _parse(raw, census)


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("missing", id="missing"),
        pytest.param("nonobject", id="nonobject"),
        pytest.param("extra-field", id="extra-field"),
        pytest.param("empty-version", id="empty-version"),
        pytest.param("relative-manifest", id="relative-manifest"),
        pytest.param("foreign-manifest", id="foreign-manifest"),
        pytest.param("nul-manifest", id="nul-manifest"),
    ),
)
def test_should_reject_export_when_cargo_llvm_cov_identity_differs(mutation: str) -> None:
    # Given: valid coverage counts with one mutated producer identity field
    census = _live_census()
    raw = _raw_report(census)
    identity = cast(dict[str, object], raw["cargo_llvm_cov"])
    if mutation == "missing":
        raw.pop("cargo_llvm_cov")
    elif mutation == "nonobject":
        raw["cargo_llvm_cov"] = []
    elif mutation == "extra-field":
        identity["extra"] = True
    elif mutation == "empty-version":
        identity["version"] = ""
    elif mutation == "relative-manifest":
        identity["manifest_path"] = "src/rust/Cargo.toml"
    elif mutation == "foreign-manifest":
        identity["manifest_path"] = "/foreign/Cargo.toml"
    else:
        identity["manifest_path"] = "\0"
    # When: producer identity is authenticated
    with pytest.raises(
        coverage_rust.RustMissingSourceReportError,
        match="COV001_RUST_MISSING_SOURCE_REPORT",
    ):
        # Then: malformed producer schema or paths fail before coverage arithmetic
        _parse(raw, census)


def test_should_record_version_when_cargo_llvm_cov_version_is_nonempty() -> None:
    # Given: a valid export carrying a nonempty producer-reported version
    census = _live_census()
    raw = _raw_report(census)
    identity = cast(dict[str, object], raw["cargo_llvm_cov"])
    identity["version"] = "development-build+local"
    # When: the strict report parser normalizes the export
    report = _parse(raw, census)
    # Then: the native toolchain owns enforcement and the report records the observed value
    assert report.tool_version == "development-build+local"


@pytest.mark.parametrize(
    ("covered", "count"),
    (
        pytest.param(True, 1, id="boolean"),
        pytest.param(-1, 1, id="negative"),
        pytest.param(2, 1, id="covered-exceeds-total"),
    ),
)
def test_should_reject_export_when_branch_integer_is_invalid(
    covered: object,
    count: int,
) -> None:
    # Given: an LLVM file summary with an invalid branch integer relation
    census = _live_census()
    raw = _raw_report(census)
    summary = cast(dict[str, object], _files(raw)[0]["summary"])
    branches = cast(dict[str, object], summary["branches"])
    branches["covered"] = covered
    branches["count"] = count
    # When: the report is normalized
    with pytest.raises(
        coverage_rust.RustBranchDataMissingError,
        match="COV001_RUST_BRANCH_DATA_MISSING",
    ):
        # Then: booleans, negatives, and impossible counts cannot enter arithmetic
        _parse(raw, census)


def test_should_reject_export_when_aggregate_branch_denominator_is_zero() -> None:
    # Given: a stable-style LLVM export with no branch mapping anywhere
    census = _live_census()
    raw = _raw_report(census)
    first_summary = cast(dict[str, object], _files(raw)[0]["summary"])
    first_summary["branches"] = _summary()["branches"]
    totals = _totals(raw)
    totals["branches"] = _summary()["branches"]
    # When: the report is normalized
    with pytest.raises(
        coverage_rust.RustBranchDataMissingError,
        match="COV001_RUST_BRANCH_DATA_MISSING",
    ):
        # Then: a line-only compiler report cannot masquerade as branch coverage
        _parse(raw, census)


def test_should_reject_export_when_declared_totals_do_not_equal_file_sums() -> None:
    # Given: a complete report whose declared line total is forged
    census = _live_census()
    raw = _raw_report(census)
    lines = cast(dict[str, object], _totals(raw)["lines"])
    lines["count"] = cast(int, lines["count"]) + 1
    # When: the report is normalized
    with pytest.raises(
        coverage_rust.RustBranchDataMissingError,
        match="COV001_RUST_BRANCH_DATA_MISSING",
    ):
        # Then: redundant aggregate totals cannot hide a missing unit
        _parse(raw, census)


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("absolute", id="absolute"),
        pytest.param("parent", id="parent"),
        pytest.param("duplicate", id="duplicate"),
        pytest.param("reordered", id="reordered"),
        pytest.param("foreign", id="foreign"),
    ),
)
def test_should_reject_export_when_llvm_filename_is_nondeterministic(mutation: str) -> None:
    # Given: one path-level mutation of an otherwise complete LLVM report
    census = _live_census()
    raw = _raw_report(census)
    files = _files(raw)
    if mutation == "absolute":
        files[0]["filename"] = "/src/rust/foreign.rs"
    elif mutation == "parent":
        files[0]["filename"] = "../foreign.rs"
    elif mutation == "duplicate":
        files[1]["filename"] = files[0]["filename"]
    elif mutation == "reordered":
        files[0], files[1] = files[1], files[0]
    else:
        files[0]["filename"] = "foreign/src/lib.rs"
    # When: deterministic path normalization runs
    with pytest.raises(
        coverage_rust.RustNondeterministicPathError,
        match="COV001_RUST_NONDETERMINISTIC_PATH",
    ):
        # Then: remap, containment, uniqueness, and ordinal order are all enforced
        _parse(raw, census)


def test_should_reject_export_when_reportable_source_is_missing() -> None:
    # Given: an LLVM export omitting one compiler-reportable production file
    census = _live_census()
    raw = _raw_report(census)
    _files(raw).pop()
    # When: the reportable census is compared with raw paths
    with pytest.raises(
        coverage_rust.RustMissingSourceReportError,
        match="COV001_RUST_MISSING_SOURCE_REPORT",
    ) as refusal:
        # Then: a missing executable file cannot disappear from the denominator
        _parse(raw, census)
    assert coverage_rust.RUST_NONREPORTABLE_PATH in str(refusal.value)


def test_should_reject_reported_nonreportable_source_when_compiler_membership_changes() -> None:
    # Given: an isolated classification fixture, not the pending live compiler census.
    relative = "src/rust/contracts/src/lib.rs"
    source_bytes = (_REPOSITORY_ROOT / relative).read_bytes()
    source = CensusFile(relative, len(source_bytes), sha256_bytes(source_bytes), "shared")
    census = coverage_rust.RustCoverageCensus((source,), (), (), (source,))
    raw = _raw_report(census)
    # When: the actual export reports the exact source declared absent by that fixture.
    _files(raw).append({"filename": relative.removeprefix("src/rust/"), "summary": _summary()})
    # Then: the existing parser refuses the classification conflict before any numeric verdict.
    with pytest.raises(
        coverage_rust.RustMissingSourceReportError,
        match=r"listed nonreportable source is executable: src/rust/contracts/src/lib\.rs",
    ) as refusal:
        _parse(raw, census)
    assert coverage_rust.RUST_NONREPORTABLE_PATH in str(refusal.value)


def test_should_reject_export_when_standalone_test_enters_production_report() -> None:
    # Given: a test file substituted for one reportable production path
    census = _live_census()
    raw = _raw_report(census)
    _files(raw)[0]["filename"] = census.tests[0].path.removeprefix("src/rust/")
    # When: the exact standalone-test exclusion boundary is checked
    with pytest.raises(
        coverage_rust.RustUnboundExclusionError,
        match="COV001_RUST_UNBOUND_EXCLUSION",
    ):
        # Then: changed filter behavior has its own registered refusal identity
        _parse(raw, census)


def test_should_ignore_unconsumed_categories_when_report_is_normalized() -> None:
    # Given: valid integer counts plus nonsensical ignored percentage metadata
    census = _live_census()
    raw = _raw_report(census)
    mutated = copy.deepcopy(raw)
    summary = cast(dict[str, Any], _files(mutated)[0]["summary"])
    cast(dict[str, Any], summary["lines"])["percent"] = "not-consumed"
    summary["functions"] = {"arbitrary": [True, None]}
    # When: only the governed integer line and branch fields are normalized
    report = _parse(mutated, census)
    # Then: ignored presentation/compiler categories cannot alter exact arithmetic
    assert report.counts == _parse(raw, census).counts
    assert coverage_rust.semantic_llvm_report(report) == coverage_rust.semantic_llvm_report(
        _parse(raw, census)
    )


def test_should_preserve_governed_semantics_when_workspace_paths_differ(
    tmp_path: Path,
) -> None:
    # Given: equivalent reports emitted in two workspaces with different ignored metadata
    census = _live_census()
    manifests = (tmp_path / "one/Cargo.toml", tmp_path / "two/Cargo.toml")
    for manifest in manifests:
        manifest.parent.mkdir()
        manifest.write_text("[workspace]\n")
    first = _raw_report(census, manifests[0])
    second = _raw_report(census, manifests[1])
    second_summary = cast(dict[str, Any], _files(second)[0]["summary"])
    second_summary["functions"] = {"workspace_specific": [1, 2, 3]}
    cast(dict[str, Any], second_summary["lines"])["percent"] = -999.0
    # When: validated reports are reduced to their governed evidence
    first_semantics = coverage_rust.semantic_llvm_report(_parse(first, census, manifests[0]))
    second_semantics = coverage_rust.semantic_llvm_report(_parse(second, census, manifests[1]))
    # Then: local paths, percentages, functions, regions, and instantiations cannot cause drift
    assert first_semantics == second_semantics
