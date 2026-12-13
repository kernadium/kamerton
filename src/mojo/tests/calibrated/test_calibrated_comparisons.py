"""Canonical TOL-001 stored-answer comparisons across all six V1 scenarios for Mojo."""

from __future__ import annotations

import hashlib
import struct
from collections import Counter
from pathlib import Path

import pytest
from calibrated_comparison_support import (
    CAPTURE_ENV,
    GRAPH_PHASES,
    NUMERIC_MODE_ENV,
    OPTIMIZER_PHASES,
    CalibratedCaptureContext,
    Direction,
    assert_graph_judgments_pass,
    assert_optimizer_comparison_passes,
    capture_context_from_environ,
    classify_verdict,
    default_environ,
    expected_calibrated_scenario_counts,
    judge_graph,
    judge_optimizer,
    read_captured_file,
    read_optimizer_members,
    repack_mutated_tensor,
    repack_transposed_tensor,
    require_numeric_mode,
    tally_verdict,
)
from kamerton_canonical.diagnostics.tolerance_numeric import (
    NumericComparisonDiagnostic,
)
from kamerton_canonical.errors import CanonicalReferenceError
from native_graph_qualification_transport import require

GRAPH_PARAM_CASES: list[tuple[str, str, Direction]] = [
    (roster, phase, direction)
    for roster, phase in GRAPH_PHASES
    for direction in ("forward", "backward")
]
OPTIMIZER_PARAM_CASES: list[tuple[str, str]] = list(OPTIMIZER_PHASES)


@pytest.fixture(scope="module")
def capture_context() -> CalibratedCaptureContext:
    try:
        return capture_context_from_environ(default_environ())
    except ValueError as error:
        pytest.fail(str(error))


@pytest.mark.parametrize(
    ("env_map", "expected_fragment"),
    [
        pytest.param({}, "must be set explicitly", id="missing-numeric-mode"),
        pytest.param({NUMERIC_MODE_ENV: ""}, "must be set explicitly", id="empty-numeric-mode"),
        pytest.param(
            {NUMERIC_MODE_ENV: "fp16"},
            "got 'fp16'",
            id="unsupported-numeric-mode",
        ),
    ],
)
def test_should_refuse_missing_or_unknown_numeric_mode_when_env_is_invalid(
    env_map: dict[str, str],
    expected_fragment: str,
) -> None:
    # Given: an environment with a missing, empty, or unsupported numeric mode variable.
    # When: require_numeric_mode validates the requested mode without defaulting.
    with pytest.raises(ValueError, match=NUMERIC_MODE_ENV) as error_info:
        require_numeric_mode(env_map)
    # Then: the refusal names KAMERTON_MOJO_CALIBRATED_NUMERIC_MODE and the exact reason.
    message = str(error_info.value)
    require(NUMERIC_MODE_ENV in message, message)
    require(expected_fragment in message, message)


def test_should_refuse_missing_or_symlink_capture_directory_when_env_is_invalid(
    tmp_path: Path,
) -> None:
    # Given: a missing capture directory env var and a symlinked capture directory path.
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    symlink_dir = tmp_path / "capture_link"
    symlink_dir.symlink_to(target_dir, target_is_directory=True)
    # When: capture_context_from_environ validates each invalid environment.
    with pytest.raises(ValueError, match=CAPTURE_ENV) as missing_info:
        capture_context_from_environ({NUMERIC_MODE_ENV: "bf16"})
    with pytest.raises(ValueError, match=CAPTURE_ENV) as symlink_info:
        capture_context_from_environ({CAPTURE_ENV: str(symlink_dir), NUMERIC_MODE_ENV: "bf16"})
    # Then: both refusals name KAMERTON_MOJO_CALIBRATED_CAPTURE_DIRECTORY and the reason.
    require("must point to a fresh capture directory" in str(missing_info.value), str(missing_info))
    require("must be a non-symlink directory" in str(symlink_info.value), str(symlink_info))


@pytest.mark.parametrize(
    ("roster_id", "phase_id", "direction"),
    GRAPH_PARAM_CASES,
    ids=[
        "1a-phase01-forward",
        "1a-phase01-backward",
        "1b-phase01-forward",
        "1b-phase01-backward",
        "1-adv-apply01-forward",
        "1-adv-apply01-backward",
        "2a-apply01-forward",
        "2a-apply01-backward",
        "2a-apply02-forward",
        "2a-apply02-backward",
        "2a-apply03-forward",
        "2a-apply03-backward",
        "2a-apply04-forward",
        "2a-apply04-backward",
        "2b-apply01-forward",
        "2b-apply01-backward",
        "2b-apply02-forward",
        "2b-apply02-backward",
        "2b-apply03-forward",
        "2b-apply03-backward",
        "2b-apply04-forward",
        "2b-apply04-backward",
        "3-apply01-forward",
        "3-apply01-backward",
        "3-apply02-forward",
        "3-apply02-backward",
        "3-apply03-forward",
        "3-apply03-backward",
        "3-apply04-forward",
        "3-apply04-backward",
    ],
)
def test_should_pass_calibrated_graph_comparison_when_mojo_executes_scenario_phase(
    capture_context: CalibratedCaptureContext,
    roster_id: str,
    phase_id: str,
    direction: Direction,
) -> None:
    # Given: captured Mojo graph output and independently stored canonical TOL-001 goldens.
    observed_bytes = read_captured_file(
        capture_context.capture_directory,
        f"{capture_context.numeric_mode}-{roster_id}-{phase_id}-{direction}",
    )
    # When: the canonical TOL-001 graph judge compares every stored role.
    judgments = judge_graph(capture_context.cases[roster_id], phase_id, direction, observed_bytes)
    # Then: every role either passes or is an expected calibrated control gap.
    assert_graph_judgments_pass(judgments, f"{roster_id}/{phase_id}/{direction}")


@pytest.mark.parametrize(
    ("roster_id", "phase_id"),
    OPTIMIZER_PARAM_CASES,
    ids=[
        "1-adv-apply01-optimizer",
        "2a-apply01-optimizer",
        "2a-apply02-optimizer",
        "2a-apply03-optimizer",
        "2a-apply04-optimizer",
        "2b-apply01-optimizer",
        "2b-apply02-optimizer",
        "2b-apply03-optimizer",
        "2b-apply04-optimizer",
        "3-apply01-optimizer",
        "3-apply02-optimizer",
        "3-apply03-optimizer",
        "3-apply04-optimizer",
    ],
)
def test_should_pass_calibrated_optimizer_comparison_when_mojo_executes_scenario_apply(
    capture_context: CalibratedCaptureContext,
    roster_id: str,
    phase_id: str,
) -> None:
    # Given: captured Mojo optimizer checkpoint members for one independent-start apply.
    members = read_optimizer_members(
        capture_context.capture_directory,
        capture_context.numeric_mode,
        roster_id,
        phase_id,
    )
    # When: the canonical TOL-001 optimizer judge compares every role and exact invariant.
    result = judge_optimizer(capture_context.cases[roster_id], phase_id, members)
    # Then: exact invariants hold and every role passes or is a calibrated control gap.
    assert_optimizer_comparison_passes(result, f"{roster_id}/{phase_id}")


def test_should_report_complete_six_scenario_coverage_when_all_mojo_bf16_phases_are_judged(
    capture_context: CalibratedCaptureContext,
) -> None:
    # Given: all 6 V1 scenarios (15 graph phases x 2 directions + 13 optimizer applies).
    per_scenario: dict[str, Counter[str]] = {
        roster: Counter() for roster in ("1a", "1b", "1-adv", "2a", "2b", "3")
    }
    # When: every graph and optimizer phase is tallied through the canonical judge.
    for roster_id, phase_id in GRAPH_PHASES:
        for direction in ("forward", "backward"):
            pack = read_captured_file(
                capture_context.capture_directory,
                f"{capture_context.numeric_mode}-{roster_id}-{phase_id}-{direction}",
            )
            for item in judge_graph(capture_context.cases[roster_id], phase_id, direction, pack):
                tally_verdict(per_scenario[roster_id], item.result)
    for roster_id, phase_id in OPTIMIZER_PHASES:
        members = read_optimizer_members(
            capture_context.capture_directory,
            capture_context.numeric_mode,
            roster_id,
            phase_id,
        )
        opt_result = judge_optimizer(capture_context.cases[roster_id], phase_id, members)
        assert_optimizer_comparison_passes(opt_result, f"{roster_id}/{phase_id}")
        for _, verdict in opt_result.comparisons:
            tally_verdict(per_scenario[roster_id], verdict)
    totals = sum(per_scenario.values(), Counter())
    print(
        "mojo_calibrated_summary",
        capture_context.numeric_mode,
        {roster: dict(counts) for roster, counts in per_scenario.items()},
        dict(totals),
    )
    # Then: all 6 scenarios report zero failures and match the registered calibration counts.
    require(totals["fail"] == 0, f"unexpected calibrated failures: {per_scenario}")
    expected_counts = expected_calibrated_scenario_counts(
        capture_context.cases, capture_context.numeric_mode
    )
    require(
        set(per_scenario) == set(expected_counts),
        f"scenario roster mismatch: {set(per_scenario)} != {set(expected_counts)}",
    )
    for roster_id, (expected_pass, expected_no_evidence) in expected_counts.items():
        require(
            per_scenario[roster_id]["pass"] == expected_pass,
            f"pass count mismatch for {roster_id}: {per_scenario[roster_id]}",
        )
        require(
            per_scenario[roster_id]["no_evidence"] == expected_no_evidence,
            f"no_evidence count mismatch for {roster_id}: {per_scenario[roster_id]}",
        )
    require(
        totals["pass"] == sum(passed for passed, _ in expected_counts.values()),
        f"total pass count mismatch: {totals}",
    )
    require(
        totals["no_evidence"] == sum(no_ev for _, no_ev in expected_counts.values()),
        f"total no_evidence count mismatch: {totals}",
    )


def test_should_reject_corrupted_forward_logits_when_planted_wrong_answer_is_judged(
    capture_context: CalibratedCaptureContext,
) -> None:
    # Given: actual Mojo 1b forward capture with the first logits element overwritten to BF16 max.
    pack = read_captured_file(
        capture_context.capture_directory,
        f"{capture_context.numeric_mode}-1b-phase01-forward",
    )
    corrupted = repack_mutated_tensor(pack, b"\x7f\x7f", target_name="logits")
    # When: the canonical TOL-001 judge evaluates the mutated pack.
    judgments = judge_graph(capture_context.cases["1b"], "phase01", "forward", corrupted)
    # Then: logits fails numerical judgment and the suite assertion helper fails closed.
    logits_judgment = next(item for item in judgments if item.stored_name == "logits")
    if not isinstance(logits_judgment.result, NumericComparisonDiagnostic):
        raise AssertionError(
            f"expected NumericComparisonDiagnostic, got {logits_judgment.result!r}"
        )
    if logits_judgment.result.passed:
        raise AssertionError("corrupted forward logits unexpectedly passed")
    if "normwise_limit" not in logits_judgment.result.failure_reason_ids:
        raise AssertionError(
            f"expected normwise_limit failure, got {logits_judgment.result.failure_reason_ids}"
        )
    with pytest.raises(ValueError, match="1b/phase01/forward failed"):
        assert_graph_judgments_pass(judgments, "1b/phase01/forward")


def test_should_reject_corrupted_backward_gradient_when_planted_nonfinite_is_judged(
    capture_context: CalibratedCaptureContext,
) -> None:
    # Given: actual Mojo 1b backward capture with the first element corrupted to +Inf.
    pack = read_captured_file(
        capture_context.capture_directory,
        f"{capture_context.numeric_mode}-1b-phase01-backward",
    )
    corrupted = repack_mutated_tensor(pack, struct.pack("<f", float("inf")))
    # When: the canonical TOL-001 judge evaluates the mutated pack.
    judgments = judge_graph(capture_context.cases["1b"], "phase01", "backward", corrupted)
    # Then: the corrupted role fails numerical judgment and the suite assertion helper.
    if not any(
        isinstance(item.result, NumericComparisonDiagnostic) and not item.result.passed
        for item in judgments
    ):
        raise AssertionError("corrupted backward gradient unexpectedly passed")
    with pytest.raises(ValueError, match="1b/phase01/backward failed"):
        assert_graph_judgments_pass(judgments, "1b/phase01/backward")


def test_should_reject_transposed_control_gap_role_when_case1a_backward_shape_drifts(
    capture_context: CalibratedCaptureContext,
) -> None:
    # Given: actual Mojo 1a backward capture where down_projection.weight is a control-gap role.
    target_role = "blocks.00000000.down_projection.weight"
    pack = read_captured_file(
        capture_context.capture_directory,
        f"{capture_context.numeric_mode}-1a-phase01-backward",
    )
    baseline = judge_graph(capture_context.cases["1a"], "phase01", "backward", pack)
    baseline_role = next(item for item in baseline if item.stored_name == target_role)
    if classify_verdict(baseline_role.result) != "no_evidence":
        raise AssertionError(f"expected no_evidence baseline for {target_role}")
    transposed = repack_transposed_tensor(pack, target_name=target_role)
    # When: the canonical TOL-001 judge evaluates the transposed control-gap tensor.
    with pytest.raises(CanonicalReferenceError, match="dtype or shape differs") as error_info:
        judge_graph(capture_context.cases["1a"], "phase01", "backward", transposed)
    # Then: even calibrated control-gap roles enforce exact dtype and shape fail-closed.
    if "dtype or shape differs" not in str(error_info.value):
        raise AssertionError(f"unexpected error message: {error_info.value}")


def test_should_reject_corrupted_optimizer_master_when_parameter_is_mutated(
    capture_context: CalibratedCaptureContext,
) -> None:
    # Given: actual Mojo 1-adv optimizer apply with one master parameter overwritten to 100.0.
    members = read_optimizer_members(
        capture_context.capture_directory, capture_context.numeric_mode, "1-adv", "apply01"
    )
    mutated_params = repack_mutated_tensor(members["parameters"], struct.pack("<f", 100.0))
    corrupted = dict(members)
    corrupted["parameters"] = mutated_params
    # When: the canonical TOL-001 optimizer judge evaluates the mutated checkpoint.
    result = judge_optimizer(capture_context.cases["1-adv"], "apply01", corrupted)
    # Then: the corrupted master parameter fails normwise_limit and the suite assertion helper.
    failed = [
        verdict
        for _, verdict in result.comparisons
        if isinstance(verdict, NumericComparisonDiagnostic) and not verdict.passed
    ]
    if not failed or not any("normwise_limit" in item.failure_reason_ids for item in failed):
        raise AssertionError(f"expected normwise_limit failure, got {failed}")
    with pytest.raises(ValueError, match="1-adv/apply01 optimizer failed"):
        assert_optimizer_comparison_passes(result, "1-adv/apply01")


def test_should_reject_corrupted_optimizer_master_when_parameter_is_nonfinite(
    capture_context: CalibratedCaptureContext,
) -> None:
    # Given: actual Mojo 1-adv optimizer apply with one master parameter overwritten to +Inf.
    members = read_optimizer_members(
        capture_context.capture_directory, capture_context.numeric_mode, "1-adv", "apply01"
    )
    mutated_params = repack_mutated_tensor(members["parameters"], struct.pack("<f", float("inf")))
    corrupted = dict(members)
    corrupted["parameters"] = mutated_params
    # When: the canonical TOL-001 optimizer judge evaluates the non-finite checkpoint.
    with pytest.raises(CanonicalReferenceError, match="non-finite") as error_info:
        judge_optimizer(capture_context.cases["1-adv"], "apply01", corrupted)
    # Then: stored-artifact admission refuses the non-finite master parameter fail-closed.
    if "non-finite" not in str(error_info.value):
        raise AssertionError(f"unexpected error message: {error_info.value}")
    if (
        hashlib.sha256(mutated_params).hexdigest()
        == hashlib.sha256(members["parameters"]).hexdigest()
    ):
        raise AssertionError("mutated parameter pack digest did not change")
