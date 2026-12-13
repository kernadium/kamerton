"""COV-001: the canonical-reference subfloor is judged from the canonical suite alone.

The canonical suite's own report is written after python_coverage_run and before any engine suite
appends; the merged report still supplies the files, the aggregate and the engine totals.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality import cli
from kamerton_quality.coverage_core import coverage_artifacts, coverage_gate, coverage_mutations
from kamerton_quality.coverage_core.coverage_floor_report import stating
from kamerton_quality.coverage_core.coverage_gate import (
    CANONICAL_REFERENCE_MINIMUM_BASIS_POINTS,
    CANONICAL_REFERENCE_SOURCE_ROOT,
    CensusFile,
    CoverageError,
    PythonRawReports,
    evaluate_raw_report,
)
from kamerton_quality.coverage_evidence import coverage_evidence
from kamerton_quality.coverage_rust import coverage_rust_input

from tools.quality.tests.coverage_core.coverage_canonical_suite_support import (
    _CANONICAL,
    _DOTNET,
    _FOUR_ENGINES,
    _INPUT_SHA256,
    _OTHER,
    _PYTHON,
    _REPOSITORY_ROOT,
    _RUST,
    _SUITE,
    _SUITE_COMMAND,
    _SUITE_NAME,
    _SUITE_PATH,
    _census,
    _decision,
    _file,
    _report,
    _with_inputs,
)


def test_should_refuse_the_subfloor_when_only_the_canonical_suite_is_below_it(
    tmp_path: Path,
) -> None:
    # Given: the merged report exactly at the floor and the canonical suite one unit below it
    census = _census(tmp_path, (_CANONICAL, "shared"))
    reports = PythonRawReports(
        _report({_CANONICAL: _file(9834, 10000)}),
        _report({_CANONICAL: _file(9833, 10000)}),
        _SUITE_NAME,
    )
    # When: the gate judges the round
    with pytest.raises(CoverageError, match="COV001_CANONICAL_REFERENCE_BELOW"):
        # Then: the canonical suite's own figure decides, so the subfloor refuses
        evaluate_raw_report(tmp_path, reports, census, ())


def test_should_judge_the_suite_and_keep_merged_totals_when_both_clear_the_floor(
    tmp_path: Path,
) -> None:
    # Given: an engine file, and a canonical file the merged report covers more than the suite
    census = _census(tmp_path, (_CANONICAL, "shared"), (_OTHER, "engine:engine"))
    merged = _report({_CANONICAL: _file(9900, 10000), _OTHER: _file(8500, 10000)})
    suite = _report({_CANONICAL: _file(9834, 10000), _OTHER: _file(0, 10000)})
    # When: the gate judges the round
    result = evaluate_raw_report(
        tmp_path, PythonRawReports(merged, suite, _SUITE_NAME), census, ("engine",)
    )
    # Then: the subfloor row carries the suite's figure; files, aggregate and engines stay merged
    subfloor = cast(list[dict[str, Any]], result["protected_source_subfloors"])[0]
    engines = cast(list[dict[str, Any]], result["engines"])
    aggregate = cast(dict[str, Any], result["aggregate"])
    assert (subfloor["status"], subfloor["judged_report"], subfloor["counts"]["covered_units"]) == (
        "passed",
        _SUITE_NAME,
        9834,
    )
    assert (aggregate["counts"]["covered_units"], engines[0]["counts"]["covered_units"]) == (
        18400,
        8500,
    )
    assert result["status"] == "passed"


@pytest.mark.parametrize(
    ("merged_file", "suite_file"),
    (
        pytest.param(_file(9900, 10000), _file(9901, 10000), id="statements"),
        pytest.param(_file(9900, 10000, (5, 10)), _file(9900, 10000, (6, 10)), id="branches"),
    ),
)
def test_should_refuse_reports_from_different_rounds_when_the_suite_exceeds_the_merged_report(
    tmp_path: Path, merged_file: dict[str, object], suite_file: dict[str, object]
) -> None:
    # Given: a canonical-suite report that covers more of a canonical file than the merged one
    census = _census(tmp_path, (_CANONICAL, "shared"))
    reports = PythonRawReports(
        _report({_CANONICAL: merged_file}), _report({_CANONICAL: suite_file}), _SUITE_NAME
    )
    # When: the gate judges the pair
    with pytest.raises(
        CoverageError, match="COV001_INVALID_INPUT: canonical-suite coverage exceeds"
    ):
        # Then: the pair is refused as inconsistent input instead of being judged
        evaluate_raw_report(tmp_path, reports, census, ())


@pytest.mark.parametrize(
    ("suite", "rule"),
    (
        pytest.param(
            _report({_CANONICAL: _file(9900, 10000)}, "7.15.2"),
            "COV001_TOOL_VERSION",
            id="tool-version",
        ),
        pytest.param(
            {"files": {_CANONICAL: _file(9900, 10000)}, "meta": {"version": "7.18.0"}},
            "COV001_BRANCH_DATA_MISSING",
            id="branch-data",
        ),
        pytest.param(_report({}), "COV001_MISSING_SOURCE_REPORT", id="file-set"),
        pytest.param(
            _report({_CANONICAL: {**_file(9900, 10000), "excluded_lines": [1]}}),
            "COV001_UNBOUND_EXCLUSION",
            id="exclusions",
        ),
    ),
)
def test_should_validate_the_suite_report_like_the_merged_one_when_it_is_malformed(
    tmp_path: Path, suite: dict[str, object], rule: str
) -> None:
    # Given: a valid merged report and a malformed canonical-suite report
    census = _census(tmp_path, (_CANONICAL, "shared"))
    reports = PythonRawReports(_report({_CANONICAL: _file(9900, 10000)}), suite, _SUITE_NAME)
    # When: the gate judges the pair
    with pytest.raises(CoverageError, match=rule):
        # Then: the canonical-suite report is refused under the merged report's own rule
        evaluate_raw_report(tmp_path, reports, census, ())


def test_should_keep_the_empty_rule_when_the_suite_denominator_is_zero(tmp_path: Path) -> None:
    # Given: an empty canonical denominator beside a covered non-canonical file
    census = _census(tmp_path, (_CANONICAL, "shared"), (_OTHER, "shared"))
    merged = _report({_CANONICAL: _file(0, 0), _OTHER: _file(10, 10)})
    suite = _report({_CANONICAL: _file(0, 0), _OTHER: _file(0, 10)})
    lines: list[str] = []
    # When: the gate states its figures and judges the round
    with stating(lines.append), pytest.raises(CoverageError) as refusal:
        evaluate_raw_report(tmp_path, PythonRawReports(merged, suite, _SUITE_NAME), census, ())
    # Then: the stated subfloor is undefined and the existing empty rule refuses
    assert lines[-1].endswith("basis_points=undefined minimum=9834 failed (empty)")
    assert refusal.value.rule_id == "COV001_CANONICAL_REFERENCE_BELOW"


def test_should_bind_the_gate_constants_when_the_decision_names_its_judged_report() -> None:
    # Given: the pinned COV-001 decision in the repository
    decision = _decision()
    # When: its canonical-reference subfloor and the command it names are read
    subfloor = next(
        row
        for row in decision["thresholds"]["protected_source_subfloors"]
        if row["source_root"] == CANONICAL_REFERENCE_SOURCE_ROOT
    )
    judged = subfloor["execution_scope"]["judged_report"]
    command = next(
        item for item in decision["execution"]["commands"] if item["id"] == _SUITE_COMMAND
    )
    order = decision["execution"]["command_order"]["ids"]
    # Then: the gate's figure, report, input and command are exactly the decision's
    assert (subfloor["source_root"], subfloor["minimum_basis_points"]) == (
        CANONICAL_REFERENCE_SOURCE_ROOT,
        CANONICAL_REFERENCE_MINIMUM_BASIS_POINTS,
    )
    assert (judged["command_id"], judged["path"], judged["retained_name"]) == (
        _SUITE_COMMAND,
        _SUITE_PATH,
        _SUITE_NAME,
    )
    assert judged["verify_input"] == _SUITE
    assert (command["argv"][-2:], command["expected_exit"]) == (["-o", _SUITE_PATH], 0)
    assert "environment_id" not in command
    position = order.index(_SUITE_COMMAND)
    assert order[position - 1 : position + 2] == [
        "python_coverage_run",
        _SUITE_COMMAND,
        "python_triton_coverage_run",
    ]


@pytest.mark.parametrize(
    ("dotnet_active", "rust_active", "expected"),
    (
        pytest.param(False, False, (_PYTHON, _SUITE), id="python-only"),
        pytest.param(True, False, (_PYTHON, _SUITE, _DOTNET), id="dotnet"),
        pytest.param(False, True, (_PYTHON, _SUITE, _RUST), id="rust"),
        pytest.param(True, True, (_PYTHON, _SUITE, _DOTNET, _RUST), id="dotnet-and-rust"),
    ),
)
def test_should_order_both_python_inputs_first_when_the_canonical_suite_is_active(
    dotnet_active: bool, rust_active: bool, expected: tuple[str, ...]
) -> None:
    # Given: one .NET and Rust activation combination with the canonical suite active
    # When: the ordered verify inputs are projected
    actual = coverage_rust_input.expected_cli_inputs(dotnet_active, rust_active, True)
    # Then: the merged then the canonical-suite input lead, then .NET, then Rust
    assert actual == expected


@pytest.mark.parametrize(
    ("engines", "inputs"),
    (
        pytest.param(("rust_educational",), (_PYTHON, _SUITE, _RUST), id="rust-only-registry"),
        pytest.param(_FOUR_ENGINES, (_PYTHON, _SUITE, _DOTNET, _RUST), id="four-engine-registry"),
    ),
)
def test_should_prepare_canonical_suite_when_the_registry_activates_rust(
    engines: tuple[str, ...], inputs: tuple[str, ...]
) -> None:
    # Given: the pinned canonical-suite execution and one registered engine set
    execution = _decision()["execution"]
    # When: the active commands are prepared
    commands = coverage_rust_input.active_commands(execution, engines, True)
    # Then: the verify inputs are exact, agree with the verify command's check, and follow order
    argv = cast(list[str], commands[-1]["argv"])
    observed = tuple(argv[index + 1] for index, token in enumerate(argv) if token == "--input")
    expected = coverage_rust_input.expected_cli_inputs(
        "dotnet_educational" in engines, True, coverage_rust_input.canonical_suite_active(commands)
    )
    identifiers = [command["id"] for command in commands]
    position = identifiers.index(_SUITE_COMMAND)
    assert observed == inputs == expected
    assert identifiers[position - 2 : position + 2] == [
        "python_coverage_run",
        "python_canonical_suite_coverage_combine",
        _SUITE_COMMAND,
        "python_triton_coverage_run",
    ]


@pytest.mark.parametrize(
    "inputs",
    (
        pytest.param((_PYTHON, _RUST, _SUITE), id="suite-after-rust"),
        pytest.param((_SUITE, _PYTHON, _RUST), id="suite-before-merged"),
        pytest.param((_PYTHON, _SUITE), id="rust-absent"),
        pytest.param((_SUITE, _RUST), id="merged-absent"),
        pytest.param((_PYTHON, _SUITE, _SUITE, _RUST), id="suite-repeated"),
        pytest.param(
            (_PYTHON, "python_canonical_suite=build/coverage/python/other.json", _RUST),
            id="suite-path-differs",
        ),
    ),
)
def test_should_refuse_preparation_when_the_verify_tuple_is_not_an_admitted_one(
    inputs: tuple[str, ...],
) -> None:
    # Given: the canonical-suite execution with its verify inputs replaced by another tuple
    execution = _with_inputs(_decision()["execution"], inputs)
    # When: the active commands are prepared
    with pytest.raises(coverage_artifacts.CoverageArtifactError) as refusal:
        coverage_rust_input.active_commands(execution, _FOUR_ENGINES, True)
    # Then: preparation refuses the denominator as invalid input before any launch
    assert (refusal.value.rule_id, str(refusal.value)) == (
        "COV001_INVALID_INPUT",
        "coverage verify input denominator differs",
    )


def test_should_pass_the_suite_raw_to_retention_when_verify_names_its_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a canonical-suite verify command and its exact three-input command line
    verify = {
        "argv": [
            "fixture",
            "--input",
            _PYTHON,
            "--input",
            _SUITE,
            "--input",
            _RUST,
            "--output-root",
            "o",
        ],
        "expected_exit": 0,
        "id": "coverage_verify",
    }
    rust_command = {
        "activation_quality_component_id": coverage_rust_input.RUST_QUALITY_COMPONENT_ID,
        "argv": ["cargo", "llvm-cov"],
        "environment_id": "rust_coverage_child",
        "expected_exit": 0,
        "id": "rust_llvm_cov_json",
        "phase": "before_verify",
    }
    execution = {"admitted_language_commands": [rust_command], "commands": [verify], "shell": False}
    flags = ["--census", "c.json", "--checker-receipt", "k.json", "--mutation-receipt", "m.json"]
    inputs = [token for item in (_PYTHON, _SUITE, _RUST) for token in ("--input", item)]
    arguments = cli.build_parser().parse_args(
        [
            "coverage",
            "verify",
            "--repository-root",
            str(tmp_path),
            *flags,
            *inputs,
            "--output-root",
            "build/coverage/results",
        ]
    )
    requests: list[coverage_evidence.RetentionRequest] = []
    monkeypatch.setattr(cli, "coverage_input", lambda *_args: (_INPUT_SHA256, {}, (), ()))
    monkeypatch.setattr(
        cli,
        "load_json_object",
        lambda path: (
            {"coverage_input_sha256": _INPUT_SHA256}
            if path.name == "c.json"
            else {"execution": execution}
        ),
    )
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path, **_kwargs: ())
    monkeypatch.setattr(
        coverage_rust_input,
        "load_component_ids",
        lambda *_args: (coverage_rust_input.RUST_QUALITY_COMPONENT_ID,),
    )

    def retain(request: coverage_evidence.RetentionRequest) -> Path:
        requests.append(request)
        return tmp_path

    monkeypatch.setattr(cli, "verify_and_retain", retain)
    # When: the exact form is verified, then the form without the canonical-suite input
    cli._run_verify(arguments)
    cast(list[str], arguments.input).remove(_SUITE)
    with pytest.raises(CoverageError, match="COV001_INVALID_INPUT: coverage input list differs"):
        cli._run_verify(arguments)
    # Then: only the exact form reached retention, carrying the canonical-suite raw path
    assert [request.canonical_suite_raw_path for request in requests] == [tmp_path / _SUITE_PATH]


def test_should_fire_the_strengthened_subfloor_mutation_when_the_merged_figure_is_at_the_floor(
    tmp_path: Path,
) -> None:
    # Given: the registered fixture, merged 9834/10000 beside canonical suite 9833/10000
    mutation_id = "COV001_CANONICAL_REFERENCE_BELOW"
    # When: the mutation runs through the coverage checker
    observed = coverage_mutations.execute_mutation(_REPOSITORY_ROOT, mutation_id, tmp_path)
    # Then: the checker rejects it with the subfloor rule
    assert observed == mutation_id


def test_should_miss_the_strengthened_fixture_when_a_gate_judges_the_merged_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a gate regressed to count the canonical subfloor from the merged report
    def merged_counts(
        _census_file: CensusFile,
        _files: Mapping[str, object],
        merged: coverage_gate.CoverageCounts,
        _lines: object,
    ) -> coverage_gate.CoverageCounts:
        return merged

    monkeypatch.setattr(coverage_gate, "_canonical_suite_counts", merged_counts)
    # When: the strengthened fixture runs against the regressed gate
    observed = coverage_mutations.execute_mutation(
        _REPOSITORY_ROOT, "COV001_CANONICAL_REFERENCE_BELOW", tmp_path
    )
    # Then: the regression is observable, so mutate-checkers would fail on it
    assert observed == "NOT_REJECTED"
