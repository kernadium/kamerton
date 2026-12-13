"""The coverage gate states every figure it judges, one line each, with integer arithmetic."""

from __future__ import annotations

from pathlib import Path

import kamerton_quality.coverage_core.coverage_gate as gate
import pytest
from kamerton_quality.coverage_core.coverage_floor_report import floor_line, stating
from kamerton_quality.coverage_core.coverage_gate import (
    CensusFile,
    CoverageCounts,
    CoverageError,
    PythonRawReports,
    evaluate_raw_report,
    sha256_bytes,
)
from kamerton_quality.coverage_core.coverage_source import counts_document
from kamerton_quality.coverage_evidence import coverage_evidence, coverage_retention_results

_CANONICAL = f"{gate.CANONICAL_REFERENCE_SOURCE_ROOT}/source.py"
_ENGINE = "src/engine/source.py"


def _census(tmp_path: Path, relative: str, owner: str) -> CensusFile:
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("value = 1\n", encoding="utf-8")
    raw = path.read_bytes()
    return CensusFile(relative, len(raw), sha256_bytes(raw), owner)


def _both(report: dict[str, object]) -> PythonRawReports:
    return PythonRawReports(report, report)


def _report(files: dict[str, tuple[int, int]]) -> dict[str, object]:
    return {
        "files": {
            path: {
                "excluded_lines": [],
                "summary": {
                    "covered_branches": 0,
                    "covered_lines": covered,
                    "excluded_lines": 0,
                    "num_branches": 0,
                    "num_statements": total,
                },
            }
            for path, (covered, total) in files.items()
        },
        "meta": {"branch_coverage": True, "version": "7.18.0"},
    }


def _evaluate(
    tmp_path: Path, canonical: tuple[int, int], engine: tuple[int, int], lines: list[str]
) -> object:
    census = (
        _census(tmp_path, _CANONICAL, "shared"),
        _census(tmp_path, _ENGINE, "engine:engine"),
    )
    report = _report({_CANONICAL: canonical, _ENGINE: engine})
    with stating(lines.append):
        return evaluate_raw_report(tmp_path, _both(report), census, ("engine",))


def test_should_state_every_judged_figure_when_the_fixture_report_passes(tmp_path: Path) -> None:
    # Given: a canonical-reference file and an engine file whose coverage clears every floor
    lines: list[str] = []
    # When: the gate evaluates the report with a line sink
    result = _evaluate(tmp_path, (9900, 10000), (8500, 10000), lines)
    # Then: each component's floor is stated without an aggregate score masking it.
    assert lines == [
        "coverage floor engine engine: covered_units=8500 total_units=10000 basis_points=8500"
        " minimum=8000 passed",
        "coverage floor subfloor canonical_reference: covered_units=9900 total_units=10000"
        " basis_points=9900 minimum=9834 passed",
    ]
    assert isinstance(result, dict)
    assert result["status"] == "passed"
    assert result["aggregate"] == {"counts": counts_document(CoverageCounts(18400, 20000, 0, 0))}


def test_should_state_the_failed_engine_floor_when_one_engine_is_below_it(tmp_path: Path) -> None:
    # Given: an engine one basis point below its floor alongside strong canonical coverage.
    lines: list[str] = []
    # When: the gate evaluates the report
    result = _evaluate(tmp_path, (30000, 30000), (7999, 10000), lines)
    # Then: the engine line says failed and the gate's unchanged verdict is failed
    assert lines[0] == (
        "coverage floor engine engine: covered_units=7999 total_units=10000 basis_points=7999"
        " minimum=8000 failed"
    )
    assert not any("coverage floor aggregate:" in line for line in lines)
    assert isinstance(result, dict)
    assert (result["engine_floor_status"], result["status"]) == ("failed", "failed")


def test_should_state_the_failed_subfloor_before_the_gate_refuses_when_it_is_below(
    tmp_path: Path,
) -> None:
    # Given: canonical-reference coverage one basis point below the protected subfloor
    lines: list[str] = []
    # When: the gate evaluates the report
    with pytest.raises(CoverageError, match="COV001_CANONICAL_REFERENCE_BELOW"):
        _evaluate(tmp_path, (9833, 10000), (8500, 10000), lines)
    # Then: the failing figure was stated before the unchanged refusal
    assert lines[-1] == (
        "coverage floor subfloor canonical_reference: covered_units=9833 total_units=10000"
        " basis_points=9833 minimum=9834 failed"
    )


@pytest.mark.parametrize(
    ("covered", "total", "minimum", "expected"),
    (
        (9834, 10000, 9834, "basis_points=9834 minimum=9834 passed"),
        (1, 3, 3333, "basis_points=3333 minimum=3333 passed"),
        (1, 3, 3334, "basis_points=3333 minimum=3334 failed"),
        (0, 0, 9000, "basis_points=undefined minimum=9000 failed (empty)"),
    ),
    ids=("exactly-at-floor", "floored-at-floor", "floored-below-floor", "empty-denominator"),
)
def test_should_state_integer_basis_points_when_a_figure_is_formatted(
    covered: int, total: int, minimum: int, expected: str
) -> None:
    # Given: counts whose exact ratio is at, just above or below a minimum, or empty
    counts = CoverageCounts(covered, total, 0, 0)
    # When: the figure is formatted
    line = floor_line("component fixture", counts, minimum)
    # Then: floored basis points and the verdict agree with 10000 * covered >= minimum * total
    assert line == (
        f"coverage floor component fixture: covered_units={covered} total_units={total} {expected}"
    )


def test_should_state_nothing_when_no_caller_is_listening(tmp_path: Path) -> None:
    # Given: a passing report evaluated outside any stating block, as the mutation controls do
    census = (_census(tmp_path, _CANONICAL, "shared"),)
    listened: list[str] = []
    # When: the gate evaluates it, then evaluates it again inside a stating block
    evaluate_raw_report(tmp_path, _both(_report({_CANONICAL: (9900, 10000)})), census, ())
    with stating(listened.append):
        evaluate_raw_report(tmp_path, _both(_report({_CANONICAL: (9900, 10000)})), census, ())
    # Then: only the listened evaluation stated its figures, and it stated no engine line
    assert [line.split(":")[0] for line in listened] == [
        "coverage floor subfloor canonical_reference",
    ]


@pytest.mark.parametrize(
    ("suite", "expected"),
    (
        pytest.param((9834, 10000), ("basis_points=9834 minimum=9834 passed", "passed"), id="at"),
        pytest.param(
            (9833, 10000),
            ("basis_points=9833 minimum=9834 failed", "COV001_CANONICAL_REFERENCE_BELOW"),
            id="below",
        ),
    ),
)
def test_should_state_the_suite_figure_when_the_merged_report_is_above_the_subfloor(
    tmp_path: Path, suite: tuple[int, int], expected: tuple[str, str]
) -> None:
    # Given: a merged report above the subfloor and the canonical suite's own report at or below it
    census = (_census(tmp_path, _CANONICAL, "shared"),)
    reports = PythonRawReports(
        _report({_CANONICAL: (9950, 10000)}),
        _report({_CANONICAL: suite}),
        "python-canonical-suite-coverage.json",
    )
    lines: list[str] = []
    result = None
    # When: the gate states its figures and then decides
    with stating(lines.append):
        try:
            result = evaluate_raw_report(tmp_path, reports, census, ())
            outcome = str(result["status"])
        except CoverageError as error:
            outcome = error.rule_id
    # Then: the subfloor uses the suite alone, not stronger coverage from the merged report.
    assert (lines[-1], outcome) == (
        "coverage floor subfloor canonical_reference: "
        f"covered_units={suite[0]} total_units={suite[1]} {expected[0]}",
        expected[1],
    )
    assert len(lines) == 1
    if result is not None:
        assert result["aggregate"] == {"counts": counts_document(CoverageCounts(9950, 10000, 0, 0))}


def _mojo_allowance() -> dict[str, object]:
    return {
        "symmetry_and_change_control": {
            "mojo_admission": {
                "disclosure": "not_measured, no pretend PASS; full correctness required",
                "finding": "no supported source/branch instrument found",
                "installed_tools": {
                    "mojo": "Mojo 1.1.0 (8189361e)",
                    "mojo_compiler": "1.1.0",
                    "max": "26.6.0",
                    "max_core": "26.6.0",
                    "max_mojo_libs": "26.6.0",
                },
                "read_scope": "bounded read-only installed help and official supplier docs",
                "recheck_date_utc": "2026-10-08",
                "recheck_trigger": "Every toolchain or container upgrade",
                "status": "not_measured",
            }
        }
    }


def _mojo_reports(decision: dict[str, object] | None) -> PythonRawReports:
    report = _report({_CANONICAL: (9900, 10000)})
    return PythonRawReports(report, report, decision=decision)


def test_should_disclose_not_measured_mojo_when_supported_coverage_is_unavailable(
    tmp_path: Path,
) -> None:
    # Given: a declared dated Mojo allowance, not coverage for its implementation.
    decision = _mojo_allowance()
    census = (_census(tmp_path, _CANONICAL, "shared"),)
    lines: list[str] = []
    # When: measured shared coverage passes while Mojo has no supported instrument.
    with stating(lines.append):
        result = evaluate_raw_report(tmp_path, _mojo_reports(decision), census, ("mojo",))
    # Then: the measured denominator is unchanged and Mojo remains explicitly not_measured.
    aggregate = result["aggregate"]
    assert isinstance(aggregate, dict)
    assert aggregate["counts"] == counts_document(CoverageCounts(9900, 10000, 0, 0))
    assert aggregate["scope_complete"] is False
    assert aggregate["not_measured_engine_ids"] == ["mojo"]
    assert result["engine_floor_status"] == "not_measured"
    engines = result["engines"]
    assert isinstance(engines, list)
    assert engines[0]["status"] == "not_measured"
    assert engines[0]["counts"] is None
    assert engines[0]["reason"] == "tooling_unavailable"
    assert lines[-1].endswith("not_measured tooling_unavailable; aggregate scope incomplete")
    assert not any("engine mojo:" in line and "passed" in line for line in lines)


def test_should_refuse_missing_mojo_report_when_the_allowance_is_absent(tmp_path: Path) -> None:
    # Given: registered Mojo with no report and no decision-declared allowance.
    census = (_census(tmp_path, _CANONICAL, "shared"),)
    # When: coverage evaluates a registered engine without a report or allowance.
    with pytest.raises(CoverageError, match="COV001_ENGINE_REPORT_MISSING") as refusal:
        evaluate_raw_report(tmp_path, _mojo_reports(None), census, ("mojo",))
    # Then: the original missing-engine refusal still binds.
    assert refusal.value.rule_id == "COV001_ENGINE_REPORT_MISSING"


@pytest.mark.parametrize(
    ("field", "value"),
    (
        pytest.param("status", "passed", id="measured-pass-status"),
        pytest.param("authority", "arbitrary waiver", id="unbound-authority"),
        pytest.param("disclosure", "", id="missing-disclosure"),
        pytest.param("installed_tools", {}, id="absent-installed-tools"),
        pytest.param("recheck_date_utc", "invalid", id="invalid-recheck-date"),
    ),
)
def test_should_refuse_mojo_allowance_when_recorded_policy_is_invalid(
    tmp_path: Path, field: str, value: object
) -> None:
    # Given: a single corrupted admission field, not a broadly allowed exemption.
    decision = _mojo_allowance()
    policy = decision["symmetry_and_change_control"]
    assert isinstance(policy, dict)
    policy["mojo_admission"][field] = value
    census = (_census(tmp_path, _CANONICAL, "shared"),)
    # When: the registered Mojo engine is evaluated under that corrupted policy.
    with pytest.raises(CoverageError, match="COV001_TAMPERED_DECISION") as refusal:
        evaluate_raw_report(tmp_path, _mojo_reports(decision), census, ("mojo",))
    # Then: invalid policy cannot skip the report or turn it into a measured pass.
    assert refusal.value.rule_id == "COV001_TAMPERED_DECISION"


def test_should_refuse_other_missing_engine_reports_when_only_mojo_is_exempt(
    tmp_path: Path,
) -> None:
    # Given: the exact Mojo allowance and a different registered engine lacking a report.
    decision = _mojo_allowance()
    census = (_census(tmp_path, _CANONICAL, "shared"),)
    # When: both registered engines are evaluated without an owned coverage report.
    with pytest.raises(CoverageError, match=r"COV001_ENGINE_REPORT_MISSING.*other") as refusal:
        evaluate_raw_report(tmp_path, _mojo_reports(decision), census, ("mojo", "other"))
    # Then: the exception never admits an arbitrary unmeasured engine.
    assert refusal.value.rule_id == "COV001_ENGINE_REPORT_MISSING"


@pytest.mark.parametrize(
    "counts",
    (
        pytest.param((9900, 10000), id="wrapper"),
        pytest.param((0, 0), id="zero-count"),
    ),
)
def test_should_refuse_measured_mojo_rows_when_policy_declares_not_measured(
    tmp_path: Path, counts: tuple[int, int]
) -> None:
    # Given: an attempted Mojo-owned measured row under a not_measured allowance.
    decision = _mojo_allowance()
    census = (_census(tmp_path, _CANONICAL, "engine:mojo"),)
    raw = _report({_CANONICAL: counts})
    # When: that attempted measured report is evaluated under the dated exception.
    with pytest.raises(CoverageError, match=r"COV001_INVALID_INPUT.*not_measured Mojo") as refusal:
        evaluate_raw_report(
            tmp_path, PythonRawReports(raw, raw, decision=decision), census, ("mojo",)
        )
    # Then: even a zero-count or Python-wrapper row cannot become Mojo measurement.
    assert refusal.value.rule_id == "COV001_INVALID_INPUT"


def test_should_keep_measured_engine_failure_when_mojo_is_unmeasured(tmp_path: Path) -> None:
    # Given: real measured coverage below another engine's unchanged floor.
    decision = _mojo_allowance()
    census = (
        _census(tmp_path, _CANONICAL, "shared"),
        _census(tmp_path, _ENGINE, "engine:other"),
    )
    raw = _report({_CANONICAL: (30000, 30000), _ENGINE: (7999, 10000)})
    # When: the Mojo coverage exception is applied solely to Mojo.
    result = evaluate_raw_report(
        tmp_path, PythonRawReports(raw, raw, decision=decision), census, ("mojo", "other")
    )
    # Then: a failed measured engine still fails regardless of strong shared coverage.
    assert result["status"] == result["engine_floor_status"] == "failed"
    engines = result["engines"]
    assert isinstance(engines, list)
    assert [row["status"] for row in engines] == ["not_measured", "failed"]


def test_should_keep_correctness_command_failure_when_mojo_coverage_is_exempt() -> None:
    # Given: the recorded coverage exception; it changes no correctness command policy.
    _mojo_allowance()
    # When: the required correctness command reports a nonzero child exit.
    with pytest.raises(CoverageError, match="COV001_COMMAND_FAILED") as refusal:
        gate.require_command_exit("test-mojo-gates", 1, 0)
    # Then: a coverage exception does not turn the failed correctness command into a pass.
    assert refusal.value.rule_id == "COV001_COMMAND_FAILED"


def test_should_preserve_not_measured_disclosure_when_existing_consumers_retain_and_replay(
    tmp_path: Path,
) -> None:
    # Given: real evaluator inputs with a valid allowance and passing measured shared coverage.
    decision = _mojo_allowance()
    # This fixture measures only canonical source: retain its existing protected floor,
    # without installing guessed minima for any unmeasured shared tool component.
    decision["thresholds"] = {
        "protected_source_subfloors": [
            {
                "component_id": "canonical_reference",
                "minimum_basis_points": gate.CANONICAL_REFERENCE_MINIMUM_BASIS_POINTS,
            }
        ],
    }
    registry = tmp_path / "spec/quality-gates.json"
    registry.parent.mkdir(parents=True)
    registry.write_bytes(gate.canonical_json_bytes({"shared_component_minimums": {}}))
    census = (_census(tmp_path, _CANONICAL, "shared"),)
    reports = _mojo_reports(decision)
    request = coverage_evidence.RetentionRequest(
        repository_root=tmp_path,
        raw_path=tmp_path / "raw.json",
        output_root=tmp_path / "evidence",
        coverage_input_sha256="a" * 64,
        digests={},
        production=census,
        engine_ids=("mojo",),
        checker_receipt=tmp_path / "check.json",
        mutation_receipt=tmp_path / "mutation.json",
        execution_receipt=tmp_path / "execution.json",
    )
    # When: existing retained-report evaluation and immutable retention/replay consume the result.
    result = coverage_retention_results.evaluate_retained_reports(
        request, (reports.merged, decision), None, ()
    )
    document = {
        "coverage_input_sha256": request.coverage_input_sha256,
        "execution": {"self_verifying_command": {}},
        "result": result,
        "status": result["status"],
    }
    normalized = gate.canonical_json_bytes(document)
    directory = coverage_evidence._retain_new(
        request, (gate.canonical_json_bytes(reports.merged), reports.merged), normalized
    )
    replay = coverage_evidence._verify_existing(directory, reports.merged, normalized)
    # Then: consumers accept policy success without dropping or relabelling unmeasured scope.
    assert replay == directory
    assert (directory / "coverage-report.json").read_bytes() == normalized
    assert result["status"] == "passed"
    assert result["engine_floor_status"] == "not_measured"
    assert result["aggregate"] == {
        "counts": counts_document(CoverageCounts(9900, 10000, 0, 0)),
        "scope_complete": False,
        "not_measured_engine_ids": ["mojo"],
    }
