"""New closed diagnostics/judgement/resource controls, no engine run or numerical proof."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.adaptive.adaptive_budget import preflight_tuning_budget, sample_file_count
from kamerton_benchmark.adaptive.adaptive_parameters import MAXIMUM_EVIDENCE_FILES
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.session_evidence import SESSION_EVIDENCE_FILES
from kamerton_benchmark.tuning.tuning_bias import (
    assess_before_bias,
    before_bias_plan,
    separation_threshold,
)
from kamerton_benchmark.tuning.tuning_judgement import (
    record_judgement,
    retained_judgement,
    validate_judgement,
)
from kamerton_benchmark.tuning.tuning_one_step import one_step_warning
from kamerton_benchmark.tuning.tuning_parameters import tuning_protocol_budget
from kamerton_benchmark.tuning.tuning_plan import comparison_result

_NON_TIED_CELLS = 6
_TIED_CELLS = 4


@pytest.mark.parametrize(
    "count,threshold", [(1, 2), (10, 3), (28, 4)], ids=["case-0-1-2", "case-1-10-3", "case-2-28-4"]
)
def test_should_derive_bias_threshold_when_actual_census_size_changes(
    count: int, threshold: int
) -> None:
    # Given: an actual predeclared census size and its exact binomial threshold.
    # When: the threshold is derived from that size, not a fixed engine count.
    # Then: the result retains the expected strict tail bound.
    assert separation_threshold(count) == threshold


def test_should_exclude_exact_ties_and_retain_the_predeclared_sign_denominator_when_checked() -> (
    None
):
    # Given: ten declared cells, including four exact point-estimate ties.
    plan = before_bias_plan([f"cell-{index}" for index in range(10)])
    results: dict[str, JsonObject] = {
        str(cell): {
            "direction": "inconclusive",
            "change_over_baseline": "1.01" if index < _NON_TIED_CELLS else "1",
            "complete_frozen_score": True,
            "fitness_checks_passed": True,
        }
        for index, cell in enumerate(require_array(plan["cell_ids"], "declared cell ids"))
    }
    # When: the bias assessment consumes that exact eligible census.
    report = assess_before_bias(plan, results)
    # Then: ties are excluded and flags remain diagnostics, never proof.
    assert report["sign_denominator"] == _NON_TIED_CELLS
    assert report["exact_ties_excluded"] == _TIED_CELLS
    assert report["two_sided_sign_p"] == "0.03125" and report["sign_flag"] is True
    assert report["separation_flag"] is False and report["bias_proven"] is False
    assert report["independence_proven"] is False


@pytest.mark.parametrize(
    "mutation",
    ["missing", "extra", "unfit", "incomplete", "plan"],
    ids=["case-0-missing", "case-1-extra", "case-2-unfit", "case-3-incomplete", "case-4-plan"],
)
def test_should_not_turn_missing_or_ineligible_aa_cells_into_a_negative_bias_check_when_checked(
    mutation: str,
) -> None:
    # Given: one eligible declared cell whose census or evidence is then corrupted.
    plan = before_bias_plan(["cell-one"])
    results: dict[str, JsonObject] = {
        "cell-one": {
            "direction": "inconclusive",
            "change_over_baseline": "1",
            "complete_frozen_score": True,
            "fitness_checks_passed": True,
        }
    }
    if mutation == "missing":
        results.clear()
    elif mutation == "extra":
        results["unplanned"] = dict(results["cell-one"])
    elif mutation == "plan":
        plan["separation_flag_count"] = 1
    else:
        results["cell-one"][
            "fitness_checks_passed" if mutation == "unfit" else "complete_frozen_score"
        ] = False
    # When: the exact corrupted assessment is submitted.
    # Then: it refuses rather than reporting a negative bias check.
    with pytest.raises(BenchmarkError, match=r"census|cell"):
        assess_before_bias(plan, results)


def test_should_charge_fixed_protocol_files_when_a_session_retains_many_exchanges() -> None:
    # Given: a small ordinary prefix with 2,048 retained session exchanges (READY, EMPTY,
    # 2,045 warm RUNs and FINISH) packed into fixed per-session evidence files.
    context: JsonObject = {
        "stage": "warm_calibration",
        "label": "baseline",
        "warm_work_count": 0,
        "declaration": {
            "tuning": {
                "transport": "ordinary_session",
                "fixed_work_count": 1,
                "warmup": {"batch_work_count": 1, "calibration_work_count": 2045},
            },
            "arms": {"baseline": {"source": {"test_only": "projection"}}},
        },
    }
    # When: protocol custody is charged to the unchanged physical file budget.
    protocol = tuning_protocol_budget(context)
    # Then: the session's fixed evidence files plus its three documents are charged, whatever
    # the exchange count, and they still count against the cap at its exact boundary.
    assert protocol[0] == SESSION_EVIDENCE_FILES + 3
    assert protocol[1] == len(canonical_json_bytes({"test_only": "projection"}))
    profile: JsonObject = {"steps": [{"input": {"byte_count": 1}, "target": {"byte_count": 1}}]}
    room = MAXIMUM_EVIDENCE_FILES - sample_file_count(1) - protocol[0]
    reference: JsonObject = {"byte_count": 0}
    preflight_tuning_budget({}, profile, [reference] * room, [1], protocol=protocol)
    with pytest.raises(BenchmarkError, match="4096 files") as caught:
        preflight_tuning_budget({}, profile, [reference] * (room + 1), [1], protocol=protocol)
    assert caught.value.code == "BENCH_ARTIFACT_BUDGET"


@pytest.mark.parametrize(
    "enabled,match,status",
    [(False, False, "disabled"), (True, True, "matched"), (True, False, "warning_mismatch")],
    ids=[
        "case-0-false-false-disabled",
        "case-1-true-true-matched",
        "case-2-true-false-warning-mismatch",
    ],
)
def test_should_keep_bit_identity_as_a_warning_not_a_correctness_claim_when_checked(
    enabled: bool, match: bool, status: str
) -> None:
    # Given: an explicitly enabled or disabled diagnostic and two synthetic identities.
    identity: JsonObject = {"status": "observed", "test_only_loss_bits": "00000000"}
    runs: list[JsonObject] = [
        {"report": {"tuning": {"one_step_identity": identity}}},
        {
            "report": {
                "tuning": {
                    "one_step_identity": identity
                    if match
                    else {**identity, "test_only_loss_bits": "0000803f"}
                }
            }
        },
    ]
    # When: the warning compares the existing one-step observations.
    result = one_step_warning(runs, enabled)
    # Then: its status never becomes numerical conformance proof.
    assert result["status"] == status and result["numerical_conformance_proof"] is False


def _judgement() -> JsonObject:
    return {
        "action": "keep",
        "rationale": "test-only simpler implementation",
        "new_paths": [],
        "special_cases": [],
        "architecture_specific_paths": [],
        "portability_cost": "none added",
        "maintenance_cost": "less code",
        "numerical_risk": "unchanged test-only contract",
    }


def test_should_keep_measured_slowdown_visible_in_bound_engineering_judgement_when_checked(
    tmp_path: Path,
) -> None:
    # Given: a retained completion with an explicitly observed slowdown.
    with closing(FileStore(tmp_path / "state")) as store:
        directory = store.create_directory(Path("comparisons/test-only"))
        store.create_once_json(directory / "complete.json", {"test_only_completion": True})
        result: JsonObject = {
            "direction": "slower",
            "observed_gain": "-0.01",
            "paired_95_interval": {"lower": "1.009", "upper": "1.011"},
        }
        # When: an engineering keep judgement is bound to that exact result.
        reference = record_judgement(
            store, directory, {"mode": "tuning_v1", "result": result}, _judgement()
        )
        # Then: the slowdown stays visible and altered result bindings refuse.
        assert retained_judgement(store.root, directory, result) == reference
        document = load_json(directory / "judgement.json", "judgement")
        assert (
            document["directly_kept_slowdown"] is True
            and document["source_landing_authorized"] is False
        )
        require_object(document["result"], "retained result")["observed_gain"] = "0"
        (directory / "judgement.json").write_bytes(canonical_json_bytes(document))
        with pytest.raises(BenchmarkError, match="binding differs"):
            retained_judgement(store.root, directory, result)


@pytest.mark.parametrize(
    "action",
    ["keep", "drop", "refer_to_maintainer"],
    ids=["keep", "drop", "refer-to-maintainer"],
)
def test_should_accept_closed_judgement_actions_when_validated(action: str) -> None:
    # Given: a complete tuning judgement carrying one of the closed engineering actions.
    value = {**_judgement(), "action": action}
    # When: validating the judgement.
    validated = validate_judgement(value)
    # Then: the closed action is accepted unchanged.
    assert validated["action"] == action


@pytest.mark.parametrize(
    "mutation",
    ["unknown", "blank", "automatic"],
    ids=["case-0-unknown", "case-1-blank", "case-2-automatic"],
)
def test_should_require_explicit_closed_cost_and_risk_judgement_when_checked(mutation: str) -> None:
    # Given: a judgement with an unknown field, empty rationale or invented action.
    value = _judgement()
    value[
        "extra" if mutation == "unknown" else "rationale" if mutation == "blank" else "action"
    ] = "invented" if mutation != "blank" else " "
    # When: the closed cost/risk declaration is validated.
    # Then: it refuses instead of silently choosing an engineering disposition.
    with pytest.raises(BenchmarkError):
        validate_judgement(value)


@pytest.mark.parametrize("blocks", [1, 2], ids=["one-block-no-interval", "two-block-interval"])
def test_should_retain_partial_gain_without_direction_when_frozen_score_is_incomplete(
    blocks: int,
) -> None:
    # Given: one or two complete synthetic ABBA blocks from an interrupted four-block score.
    runs: list[JsonObject] = [
        {
            "label": "baseline" if ordinal % 4 in (0, 3) else "change",
            "raw": {
                "tuning": {
                    "context": {
                        "stage": "score",
                        "supplemental_run": "deferred",
                        "declaration": {"tuning": {"fixed_work_count": 1}},
                    }
                }
            },
            "report": {
                "tuning": {
                    "duration_ns": duration,
                    "fitness_complaints": [],
                    "scope": "synthetic_control",
                }
            },
        }
        for ordinal, duration in enumerate([1000, 500, 500, 1000] * blocks)
    ]
    # When: terminal analysis records the interruption rather than replacing incomplete work.
    result = comparison_result(runs, {"plan": {"scored_block_count": 4}}, True)
    # Then: gain survives, but neither direction nor margin can be earned.
    assert result["observed_gain"] == "0.5" and result["direction"] == "inconclusive"
    assert result["complete_frozen_score"] is False
    assert not result["within_three_percent_margin"]
    assert result["interval_status"] == ("not_assessed" if blocks == 1 else "observed")
    assert (result["paired_95_interval"] is None) is (blocks == 1)
