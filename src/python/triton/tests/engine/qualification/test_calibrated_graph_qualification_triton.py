"""Triton BF16 qualification tests across all six retained scenarios, judged by TOL-001.

The judge and every scenario's tolerances are the shared canonical ones used by the other
engines' calibrated tests; no bound is chosen here. GPU capture tests run under ``-m rocm``,
while host transport, inventory, and planted negative-control tests run under ``-m 'not rocm'``.
"""

from pathlib import Path
from typing import Final

import pytest
import torch

from tests.engine.qualification.calibrated_graph_qualification_support import (
    RoleVerdictSummary,
    ScenarioPhaseVerdictSummary,
    authenticate_prepared_scenario_on_host,
    capture_case1b,
    capture_scenario,
    judge_case1b,
    judge_scenario,
    prepare_scenario_sources,
    verify_golden_transport,
    verify_phase_tables,
    verify_planted_negative_controls,
)

SOURCE_ROOT = Path(__file__).resolve().parents[6]
_SCENARIO_ROSTER_IDS: Final[tuple[str, ...]] = ("1a", "1b", "1-adv", "2a", "2b", "3")


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "roster_id" in metafunc.fixturenames:
        metafunc.parametrize(
            "roster_id",
            _SCENARIO_ROSTER_IDS,
            ids=("1a", "1b", "1-adv", "2a", "2b", "3"),
        )


def _assert_role_summary_closes(summary: RoleVerdictSummary) -> None:
    assert summary.role_key_set_exact is True
    assert summary.exact_failure_count == 0
    assert summary.passed_roles == summary.expected_passed_roles
    assert summary.calibration_control_gaps == summary.expected_control_gaps
    assert summary.total_roles == summary.passed_roles + summary.calibration_control_gaps


def _assert_scenario_summary_matches_calibration(
    summaries: tuple[ScenarioPhaseVerdictSummary, ...],
) -> None:
    assert summaries
    for phase in summaries:
        _assert_role_summary_closes(phase.forward)
        _assert_role_summary_closes(phase.backward)
        if phase.phase_id.startswith("apply"):
            assert phase.optimizer is not None
            _assert_role_summary_closes(phase.optimizer)
        else:
            assert phase.optimizer is None


def _log_triton_gpu_device() -> None:
    props = torch.cuda.get_device_properties(0)
    print(f"TRITON_DEVICE name={props.name} arch={getattr(props, 'gcnArchName', 'unknown')}")


@pytest.fixture(scope="module")
def case1b(tmp_path_factory: pytest.TempPathFactory) -> Path:
    _log_triton_gpu_device()
    directory = tmp_path_factory.mktemp("triton-case1b")
    capture_case1b(SOURCE_ROOT, directory)
    return directory


@pytest.mark.rocm
class WhenCalibratedCase1bRunsOnTheBfloat16GpuRoute:
    def should_pass_every_stored_role_under_the_case_tolerances(self, case1b: Path) -> None:
        # Given: the engine's own stores of retained case1b and the case's own TOL-001 scope.
        # When: TOL-001's calibrated graph judge runs on every stored role.
        verdicts = judge_case1b(SOURCE_ROOT, case1b)

        # Then: every role passes and no role is missing or unjudged.
        assert verdicts
        assert all(verdicts.values()), {
            role: passed for role, passed in verdicts.items() if not passed
        }

    def should_fail_when_the_largest_logit_is_halved(self, case1b: Path) -> None:
        # Given: the engine's own passing stores with the largest logit halved.
        # When: the same calibrated judge runs on the corrupted forward store.
        verdicts = judge_case1b(SOURCE_ROOT, case1b, largest_logit_halved=True)

        # Then: the logits role fails; the judge catches a wrong answer of the old tests' kind.
        assert verdicts["forward:logits"] is False


@pytest.mark.rocm
class WhenCalibratedSixScenariosRunOnTheBfloat16GpuRoute:
    def should_pass_every_calibrated_graph_and_optimizer_role_across_all_six_scenarios(
        self, tmp_path: Path, roster_id: str
    ) -> None:
        # Given: Triton BF16 GPU forward, backward, and optimizer stores for one scenario.
        _log_triton_gpu_device()
        capture_scenario(SOURCE_ROOT, tmp_path, roster_id)

        # When: the canonical TOL-001 judge evaluates every phase under its authenticated scope.
        summaries = judge_scenario(SOURCE_ROOT, tmp_path, roster_id)

        # Then: exact key sets close and pass/control-gap counts match calibration.json.
        _assert_scenario_summary_matches_calibration(summaries)


class WhenTritonQualificationHarnessRunsOnHost:
    def should_prepare_and_authenticate_every_scenario_source_and_cache_inventory_on_host(
        self, tmp_path: Path, roster_id: str
    ) -> None:
        # Given: one retained BF16 scenario prepared through Triton's qualification child.
        phases = prepare_scenario_sources(SOURCE_ROOT, tmp_path, roster_id)

        # When: Triton's host configuration, cache, parameter, and optimizer codecs authenticate it.
        configuration = authenticate_prepared_scenario_on_host(tmp_path, phases)

        # Then: phase inventories close and optimizer presence matches apply phases.
        assert configuration.model_configuration.block_count > 0
        assert phases
        assert all(phase.has_optimizer is phase.phase_id.startswith("apply") for phase in phases)

    def should_close_every_scenario_role_set_and_count_when_golden_stores_traverse_triton_judge(
        self, tmp_path: Path, roster_id: str
    ) -> None:
        # Given: retained golden forward, backward, and optimizer stores packed in Triton's layout.
        # When: Triton's judge subprocess runs the canonical TOL-001 graph and optimizer judges.
        summaries = verify_golden_transport(SOURCE_ROOT, tmp_path, roster_id)

        # Then: exact key-set closure and calibration-derived counts hold without GPU.
        _assert_scenario_summary_matches_calibration(summaries)

    def should_close_all_stored_scenario_phases_and_calibration_rows_against_tables(self) -> None:
        # Given: all six retained BF16 manifests, phase tables, and calibration.json.
        # When: two-way phase/calibration closure and missing apply starting-parameters refusal run.
        # Then: stored manifests and BF16 calibration rows close two-way with zero fallbacks.
        assert verify_phase_tables(SOURCE_ROOT) is True

    def should_reject_planted_wrong_graph_and_optimizer_answers_under_canonical_judge(
        self,
    ) -> None:
        # Given: retained 1b forward logits and 1-adv apply01 moments with planted wrong values.
        # When: Triton's judge subprocess executes both shared canonical negative controls.
        verdict = verify_planted_negative_controls(SOURCE_ROOT)

        # Then: both the graph and optimizer canonical judges reject the corrupted stores.
        assert verdict.graph_rejected is True
        assert verdict.optimizer_rejected is True
