"""Planted-mismatch negative controls for six-scenario qualification set-equality checks."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path

import pytest
from kamerton_canonical.diagnostics.native_graph_comparison import NativeGraphRoleJudgment
from kamerton_canonical.diagnostics.tolerance_calibration_records import CalibratedRoleIdentity
from kamerton_canonical.diagnostics.tolerance_numeric import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
    ToleranceComparisonVerdict,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.optimizer.tolerance.tolerance_comparison import OptimizerApplyRoleComparison
from kamerton_python_test_support import graph_qualification as gq
from kamerton_python_test_support.graph_qualification import (
    SCENARIO_ROSTER_IDS,
    GraphPhaseJudgments,
    OptimizerPhaseJudgments,
    ScenarioCaseBundle,
    ScenarioPhaseJudgments,
    SixScenarioJudgments,
    assert_graph_phase_roles,
    assert_optimizer_phase_roles,
    assert_planted_wrong_graph_rejected,
    assert_planted_wrong_optimizer_rejected,
    assert_six_scenario_phase_tables_complete,
    load_scenario_case_bundle,
)

SOURCE_ROOT = Path(__file__).resolve().parents[5]
_CONTROL_REASON = gq._CALIBRATION_CONTROL_REASON


def _passing_diagnostic(comparison_id: str) -> NumericComparisonDiagnostic:
    return NumericComparisonDiagnostic(
        comparison_id=comparison_id,
        passed=True,
        reference_norm=1.0,
        error_norm=0.0,
        absolute_limit=1e-3,
        relative_limit=None,
        effective_limit=1e-3,
        maximum_absolute_error=0.0,
        maximum_finite_relative_error=None,
        first_violating_flat_index=None,
        bf16_mismatch_count=0,
        bf16_permitted_mismatch_count=0,
        maximum_nonexempt_bf16_code_distance=0,
        failure_reason_ids=(),
    )


def _no_evidence(reason_id: str = _CONTROL_REASON) -> NoEvidence:
    return NoEvidence(
        status="no_evidence",
        reason_id=reason_id,
        unresolved_requirement_ids=("control",),
    )


def _comparison_no_evidence(reason_id: str = _CONTROL_REASON) -> ComparisonNoEvidence:
    return ComparisonNoEvidence(
        status="no_evidence",
        reason_id=reason_id,
        detail_ids=("control",),
    )


def _verdict(status: str) -> ToleranceComparisonVerdict:
    if status == "pass":
        return ToleranceComparisonVerdict(
            status="pass", comparisons=(), exact_failure_reason_ids=()
        )
    return ToleranceComparisonVerdict(status="fail", comparisons=(), exact_failure_reason_ids=())


def _graph_judgments(
    *,
    expected_roles: frozenset[str],
    control_gaps: frozenset[str] = frozenset(),
) -> GraphPhaseJudgments:
    rows = tuple(
        NativeGraphRoleJudgment(
            stored_name=name,
            result=_no_evidence() if name in control_gaps else _passing_diagnostic(name),
        )
        for name in sorted(expected_roles)
    )
    return GraphPhaseJudgments(
        judgments=rows,
        expected_role_names=expected_roles,
        expected_control_gap_names=control_gaps,
    )


def _optimizer_judgments(
    *,
    expected_roles: frozenset[str],
    control_gaps: frozenset[str] = frozenset(),
) -> OptimizerPhaseJudgments:
    comparisons = tuple(
        (
            name,
            _comparison_no_evidence() if name in control_gaps else _passing_diagnostic(name),
        )
        for name in sorted(expected_roles)
    )
    whole_asset: ComparisonNoEvidence | ToleranceComparisonVerdict = (
        _comparison_no_evidence() if control_gaps else _verdict("pass")
    )
    return OptimizerPhaseJudgments(
        comparison=OptimizerApplyRoleComparison(
            comparisons=comparisons,
            whole_asset_result=whole_asset,
            exact_failure_reason_ids=(),
        ),
        expected_role_names=expected_roles,
        expected_control_gap_names=control_gaps,
    )


def _complete_observed_phases() -> SixScenarioJudgments:
    observed: SixScenarioJudgments = {}
    graph_stub = _graph_judgments(expected_roles=frozenset({"logits"}))
    opt_stub = _optimizer_judgments(expected_roles=frozenset({"weight.master_parameter"}))
    for case in gq._GRAPH_SCENARIO_CASES:
        observed.setdefault(case.roster_id, {})[case.phase_id] = ScenarioPhaseJudgments(
            forward=graph_stub,
            backward=graph_stub,
            optimizer=opt_stub if case.phase_id.startswith("apply") else None,
        )
    return observed


class WhenPhaseTableSetEqualityChecksDetectMismatches:
    def should_pass_when_clean_observed_and_planted_rejection_helpers_run(self) -> None:
        # Given: the unmodified retained six-scenario bundles and complete observed phase map
        observed = _complete_observed_phases()

        # When: table completeness and planted graph/optimizer rejection controls run
        assert_six_scenario_phase_tables_complete(SOURCE_ROOT, observed)
        assert_planted_wrong_graph_rejected(SOURCE_ROOT)
        assert_planted_wrong_optimizer_rejected(SOURCE_ROOT)

        # Then: all clean baselines and built-in planted rejections succeed
        assert set(observed) == set(SCENARIO_ROSTER_IDS)

    def should_reject_missing_and_extra_stored_graph_phases_when_bundles_diverge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: all six retained BF16 scenario bundles
        bundles: dict[str, ScenarioCaseBundle] = {
            roster: load_scenario_case_bundle(SOURCE_ROOT, roster) for roster in SCENARIO_ROSTER_IDS
        }
        missing_phase_bundles = {
            **bundles,
            "2a": dataclasses.replace(bundles["2a"], phases=bundles["2a"].phases[:-1]),
        }
        extra_phase = dataclasses.replace(bundles["2a"].phases[-1], phase_id="apply99")
        extra_phase_bundles = {
            **bundles,
            "2a": dataclasses.replace(bundles["2a"], phases=(*bundles["2a"].phases, extra_phase)),
        }

        # When: stored graph phases either omit a phase or add an undeclared phase
        for replaced in (missing_phase_bundles, extra_phase_bundles):
            monkeypatch.setattr(
                gq,
                "load_scenario_case_bundle",
                lambda _root, roster, bundles_override=replaced: bundles_override[roster],
            )
            # Then: two-way stored graph phase equality fails closed in both directions
            with pytest.raises(
                AssertionError, match="stored graph phases differ from declared table"
            ):
                assert_six_scenario_phase_tables_complete(SOURCE_ROOT)

    def should_reject_missing_and_extra_stored_optimizer_phases_when_members_diverge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: all six retained BF16 scenario bundles
        bundles = {
            roster: load_scenario_case_bundle(SOURCE_ROOT, roster) for roster in SCENARIO_ROSTER_IDS
        }
        adv_phase = bundles["1-adv"].phases[0]
        missing_opt_members = {
            key: value
            for key, value in adv_phase.members.items()
            if key != f"{adv_phase.phase_id}_optimizer_tolerance"
        }
        missing_opt_bundles = {
            **bundles,
            "1-adv": dataclasses.replace(
                bundles["1-adv"],
                phases=(dataclasses.replace(adv_phase, members=missing_opt_members),),
            ),
        }
        phase_1a = bundles["1a"].phases[0]
        extra_opt_members = {
            **phase_1a.members,
            f"{phase_1a.phase_id}_optimizer_tolerance": adv_phase.members[
                f"{adv_phase.phase_id}_optimizer_tolerance"
            ],
        }
        extra_opt_bundles = {
            **bundles,
            "1a": dataclasses.replace(
                bundles["1a"],
                phases=(dataclasses.replace(phase_1a, members=extra_opt_members),),
            ),
        }

        # When: stored optimizer phases either omit an apply phase or add one to a graph-only case
        for replaced in (missing_opt_bundles, extra_opt_bundles):
            monkeypatch.setattr(
                gq,
                "load_scenario_case_bundle",
                lambda _root, roster, bundles_override=replaced: bundles_override[roster],
            )
            # Then: two-way stored optimizer phase equality fails closed in both directions
            with pytest.raises(
                AssertionError, match="stored optimizer phases differ from declared table"
            ):
                assert_six_scenario_phase_tables_complete(SOURCE_ROOT)

    def should_reject_duplicate_phase_table_entries_when_tables_repeat(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: duplicated graph and optimizer phase tables
        # When: a duplicate ScenarioPhaseRef is planted in each table
        # Then: both table duplicate guards reject the non-injective table
        with monkeypatch.context() as patch:
            patch.setattr(
                gq,
                "_GRAPH_SCENARIO_CASES",
                (*gq._GRAPH_SCENARIO_CASES, gq._GRAPH_SCENARIO_CASES[0]),
            )
            with pytest.raises(AssertionError, match="duplicate graph phase table entries"):
                assert_six_scenario_phase_tables_complete(SOURCE_ROOT)

        with monkeypatch.context() as patch:
            patch.setattr(
                gq,
                "_OPTIMIZER_SCENARIO_CASES",
                (*gq._OPTIMIZER_SCENARIO_CASES, gq._OPTIMIZER_SCENARIO_CASES[0]),
            )
            with pytest.raises(AssertionError, match="duplicate optimizer phase table entries"):
                assert_six_scenario_phase_tables_complete(SOURCE_ROOT)

    def should_reject_missing_and_extra_observed_phases_when_captures_diverge(self) -> None:
        # Given: complete observed phase captures across all six scenarios
        missing_graph = _complete_observed_phases()
        del missing_graph["2a"]["apply04"]

        extra_graph = _complete_observed_phases()
        extra_graph["2a"]["apply05"] = extra_graph["2a"]["apply04"]

        missing_opt = _complete_observed_phases()
        missing_opt["1-adv"]["apply01"] = dataclasses.replace(
            missing_opt["1-adv"]["apply01"], optimizer=None
        )

        extra_opt = _complete_observed_phases()
        extra_opt["1a"]["phase01"] = dataclasses.replace(
            extra_opt["1a"]["phase01"],
            optimizer=extra_opt["1-adv"]["apply01"].optimizer,
        )

        # When: each planted observed phase omission or addition is validated
        # Then: both graph and optimizer observed phase checks fail closed with distinct messages
        for bad_graph in (missing_graph, extra_graph):
            with pytest.raises(
                AssertionError, match="observed graph phases differ from declared table"
            ):
                assert_six_scenario_phase_tables_complete(SOURCE_ROOT, bad_graph)
        for bad_opt in (missing_opt, extra_opt):
            with pytest.raises(
                AssertionError, match="observed optimizer phases differ from declared table"
            ):
                assert_six_scenario_phase_tables_complete(SOURCE_ROOT, bad_opt)


class WhenCalibrationKeySetEqualityChecksDetectMismatches:
    def should_reject_missing_and_extra_bf16_calibration_keys_when_rows_diverge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the real retained calibration row mapping
        real_rows = dict(gq._calibration_rows(SOURCE_ROOT))
        graph_key = next(key for key in real_rows if key[2] == "bf16" and key[4] == "graph")
        missing_graph_rows = {key: row for key, row in real_rows.items() if key != graph_key}
        stray_key: CalibratedRoleIdentity = (
            graph_key[0],
            graph_key[1],
            "bf16",
            graph_key[3],
            "graph",
            "planted_unexpected_role",
        )
        extra_bf16_rows = {**real_rows, stray_key: real_rows[graph_key]}

        # When: a BF16 calibration key is either omitted or added outside stored manifests
        for mutated_rows in (missing_graph_rows, extra_bf16_rows):
            monkeypatch.setattr(
                gq,
                "_calibration_rows",
                lambda _root, rows=mutated_rows: rows,
            )
            # Then: two-way BF16 calibration-key closure rejects both directions with exact message
            with pytest.raises(
                AssertionError,
                match="bf16 calibration keys differ from stored scenario manifests",
            ):
                assert_six_scenario_phase_tables_complete(SOURCE_ROOT)

    def should_reject_missing_extra_and_duplicate_optimizer_rows_when_rows_diverge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the real calibration rows and 1-adv/apply01 optimizer phase context
        real_rows = dict(gq._calibration_rows(SOURCE_ROOT))
        adv_context = load_scenario_case_bundle(SOURCE_ROOT, "1-adv").phases[0]
        phase_prefix = (*adv_context.scope.case_identity, adv_context.phase_id)
        opt_keys = [key for key in real_rows if key[:4] == phase_prefix and key[4] != "graph"]
        assert len(opt_keys) >= 2
        first_key, second_key = opt_keys[0], opt_keys[1]

        missing_opt_rows: Mapping[CalibratedRoleIdentity, Mapping[str, object]] = {
            key: row for key, row in real_rows.items() if key != first_key
        }
        extra_key: CalibratedRoleIdentity = (
            *phase_prefix,
            first_key[4],
            "planted_unexpected_optimizer_role",
        )
        extra_opt_rows: Mapping[CalibratedRoleIdentity, Mapping[str, object]] = {
            **real_rows,
            extra_key: {**real_rows[first_key], "comparison_id": "planted.unexpected.role"},
        }
        duplicate_id_rows: Mapping[CalibratedRoleIdentity, Mapping[str, object]] = {
            **real_rows,
            second_key: {
                **real_rows[second_key],
                "comparison_id": real_rows[first_key]["comparison_id"],
            },
        }

        # When: an optimizer calibration row is omitted, added, or collides on comparison_id
        for mutated_rows in (missing_opt_rows, extra_opt_rows, duplicate_id_rows):
            monkeypatch.setattr(
                gq,
                "_calibration_rows",
                lambda _root, rows=mutated_rows: rows,
            )
            # Then: optimizer calibration-key closure fails closed naming the roster and phase
            with pytest.raises(KeyError, match=r"calibrated optimizer rows for 1-adv/apply01"):
                assert_six_scenario_phase_tables_complete(SOURCE_ROOT)


class WhenJudgmentRoleSetEqualityChecksDetectMismatches:
    def should_reject_graph_role_and_control_gap_mismatches_when_planted(self) -> None:
        # Given: valid graph phase judgments with and without an expected control gap
        expected = frozenset({"logits", "loss", "hidden"})
        baseline = _graph_judgments(expected_roles=expected)
        with_gap = _graph_judgments(expected_roles=expected, control_gaps=frozenset({"hidden"}))
        assert_graph_phase_roles(baseline)
        assert_graph_phase_roles(with_gap)

        # When: graph roles are omitted, added, duplicated, or mismatch control-gap expectations
        mutated_cases: tuple[tuple[GraphPhaseJudgments, str], ...] = (
            (
                dataclasses.replace(baseline, judgments=baseline.judgments[:-1]),
                "judged role count differs from expected roles",
            ),
            (
                dataclasses.replace(
                    baseline,
                    judgments=(
                        *baseline.judgments,
                        NativeGraphRoleJudgment(
                            stored_name="planted_extra",
                            result=_passing_diagnostic("planted_extra"),
                        ),
                    ),
                ),
                "judged role count differs from expected roles",
            ),
            (
                dataclasses.replace(
                    baseline,
                    judgments=(
                        baseline.judgments[0],
                        baseline.judgments[0],
                        baseline.judgments[1],
                    ),
                ),
                "judged role count differs from expected roles",
            ),
            (
                dataclasses.replace(
                    baseline,
                    judgments=(
                        baseline.judgments[0],
                        baseline.judgments[1],
                        NativeGraphRoleJudgment(
                            stored_name="planted_substituted",
                            result=_passing_diagnostic("planted_substituted"),
                        ),
                    ),
                ),
                "judged role set differs from expected roles",
            ),
            (
                dataclasses.replace(with_gap, expected_control_gap_names=frozenset()),
                "control-gap role set differs from expected control gaps",
            ),
            (
                dataclasses.replace(baseline, expected_control_gap_names=frozenset({"hidden"})),
                "control-gap role set differs from expected control gaps",
            ),
            (
                dataclasses.replace(
                    with_gap,
                    judgments=tuple(
                        NativeGraphRoleJudgment(
                            stored_name=item.stored_name,
                            result=_no_evidence("unexpected_reason"),
                        )
                        if item.stored_name == "hidden"
                        else item
                        for item in with_gap.judgments
                    ),
                ),
                "unresolved control-gap role reason differs from calibration control reason",
            ),
        )

        # Then: every planted graph mismatch trips its specific expected invariant message
        for mutated, expected_match in mutated_cases:
            with pytest.raises(AssertionError, match=expected_match):
                assert_graph_phase_roles(mutated)

    def should_reject_optimizer_role_and_control_gap_mismatches_when_planted(self) -> None:
        # Given: valid optimizer phase judgments with and without an expected control gap
        expected = frozenset({"beta_1", "beta_2", "weight.first_moment"})
        baseline = _optimizer_judgments(expected_roles=expected)
        with_gap = _optimizer_judgments(
            expected_roles=expected, control_gaps=frozenset({"weight.first_moment"})
        )
        assert_optimizer_phase_roles(baseline)
        assert_optimizer_phase_roles(with_gap)

        # When: optimizer roles are missing, extra, duplicated, or mismatch control-gap sets
        comparisons = baseline.comparison.comparisons
        mutated_cases: tuple[tuple[OptimizerPhaseJudgments, str], ...] = (
            (
                dataclasses.replace(
                    baseline,
                    comparison=dataclasses.replace(
                        baseline.comparison, comparisons=comparisons[:-1]
                    ),
                ),
                "judged role count differs from expected roles",
            ),
            (
                dataclasses.replace(
                    baseline,
                    comparison=dataclasses.replace(
                        baseline.comparison,
                        comparisons=(
                            *comparisons,
                            ("planted_extra", _passing_diagnostic("planted_extra")),
                        ),
                    ),
                ),
                "judged role count differs from expected roles",
            ),
            (
                dataclasses.replace(
                    baseline,
                    comparison=dataclasses.replace(
                        baseline.comparison,
                        comparisons=(comparisons[0], comparisons[0], comparisons[1]),
                    ),
                ),
                "judged role count differs from expected roles",
            ),
            (
                dataclasses.replace(with_gap, expected_control_gap_names=frozenset()),
                "control-gap role set differs from expected control gaps",
            ),
            (
                dataclasses.replace(
                    baseline, expected_control_gap_names=frozenset({"weight.first_moment"})
                ),
                "control-gap role set differs from expected control gaps",
            ),
        )

        # Then: every planted optimizer role-set or control-gap mismatch trips its exact message
        for mutated, expected_match in mutated_cases:
            with pytest.raises(AssertionError, match=expected_match):
                assert_optimizer_phase_roles(mutated)

    def should_reject_optimizer_exact_and_whole_asset_mismatches_when_planted(self) -> None:
        # Given: valid optimizer phase judgments with and without an expected control gap
        expected = frozenset({"beta_1", "beta_2", "weight.first_moment"})
        baseline = _optimizer_judgments(expected_roles=expected)
        with_gap = _optimizer_judgments(
            expected_roles=expected, control_gaps=frozenset({"weight.first_moment"})
        )

        # When: optimizer judgments are absent, have exact failures, or mismatch whole-asset status
        def _with_result(
            source: OptimizerPhaseJudgments,
            result: ToleranceComparisonVerdict | ComparisonNoEvidence,
        ) -> OptimizerPhaseJudgments:
            return dataclasses.replace(
                source, comparison=dataclasses.replace(source.comparison, whole_asset_result=result)
            )

        mutated_cases: tuple[tuple[OptimizerPhaseJudgments | None, str], ...] = (
            (None, "optimizer phase judgments are absent"),
            (
                dataclasses.replace(
                    baseline,
                    comparison=dataclasses.replace(
                        baseline.comparison, exact_failure_reason_ids=("exact_mismatch",)
                    ),
                ),
                r"exact optimizer failures:.*exact_mismatch",
            ),
            (_with_result(with_gap, _verdict("pass")), "whole-asset optimizer status mismatch:"),
            (
                _with_result(baseline, _comparison_no_evidence()),
                "whole-asset optimizer status mismatch:",
            ),
            (_with_result(baseline, _verdict("fail")), "whole-asset optimizer status mismatch:"),
        )

        # Then: every planted exact or whole-asset mismatch trips its specific expected message
        for mutated, expected_match in mutated_cases:
            with pytest.raises(AssertionError, match=expected_match):
                assert_optimizer_phase_roles(mutated)
