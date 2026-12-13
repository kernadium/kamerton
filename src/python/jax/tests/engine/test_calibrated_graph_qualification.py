"""Actual retained BF16 role acceptance across all six canonical scenarios.

Each route is judged on its own against the canonical goldens under the case's tolerances: the
GPU rows run in the physical ROCm lane, the CPU rows run on the host CPU route.
"""

from collections.abc import Mapping
from pathlib import Path

import pytest
from kamerton_python_test_support.graph_qualification import (
    SCENARIO_ROSTER_IDS,
    GraphPhase,
    ScenarioPhaseRef,
    SixScenarioJudgments,
    StoredGraphJudgments,
    assert_graph_phase_roles,
    assert_optimizer_phase_roles,
    assert_planted_wrong_graph_rejected,
    assert_planted_wrong_optimizer_rejected,
    assert_six_scenario_phase_tables_complete,
    assert_stored_graph_role_passes,
    parametrize_six_scenario_roles,
)

from engine.calibrated_graph_qualification_support import (
    CPU_ROUTE,
    GPU_ROUTE,
    capture_and_judge,
    capture_and_judge_scenario,
)
from kamerton_jax._internal import execution_device

SOURCE_ROOT = Path(__file__).resolve().parents[5]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    parametrize_six_scenario_roles(metafunc, SOURCE_ROOT)


@pytest.fixture(
    scope="module",
    params=(
        pytest.param(GPU_ROUTE, marks=pytest.mark.rocm, id="jax-grad"),
        pytest.param(CPU_ROUTE, id="cpu-jax-grad"),
    ),
)
def judgments(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
) -> StoredGraphJudgments:
    route: Mapping[str, str] = request.param
    evidence = tmp_path_factory.mktemp("jax-" + route["backend_id"] + "-jax_grad")
    print("qualification-only actual stores:", evidence)
    if route is GPU_ROUTE:
        return capture_and_judge(SOURCE_ROOT, evidence)
    with pytest.MonkeyPatch.context() as patch:
        # The CPU route's admission would select its device class; this capture runs below it.
        patch.setattr(execution_device._SELECTION, "current", execution_device.CPU_DEVICE)
        return capture_and_judge(SOURCE_ROOT, evidence, route)


@pytest.fixture(
    scope="module",
    params=(
        pytest.param(GPU_ROUTE, marks=pytest.mark.rocm, id="gpu-jax-grad"),
        pytest.param(CPU_ROUTE, id="cpu-jax-grad"),
    ),
)
def six_scenario_judgments(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
) -> SixScenarioJudgments:
    route: Mapping[str, str] = request.param
    evidence = tmp_path_factory.mktemp("jax-six-scenarios-" + route["backend_id"])
    print("six-scenario qualification actual stores:", evidence)
    if route is GPU_ROUTE:
        return {
            roster_id: capture_and_judge_scenario(SOURCE_ROOT, evidence, roster_id, GPU_ROUTE)
            for roster_id in SCENARIO_ROSTER_IDS
        }
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution_device._SELECTION, "current", execution_device.CPU_DEVICE)
        return {
            roster_id: capture_and_judge_scenario(SOURCE_ROOT, evidence, roster_id, CPU_ROUTE)
            for roster_id in SCENARIO_ROSTER_IDS
        }


def test_should_pass_own_stored_role_when_authenticated_calibrated_case1b_is_executed(
    judgments: StoredGraphJudgments,
    phase: GraphPhase,
    stored_name: str,
) -> None:
    # Given: actual engine stores and exactly the retained phase's owning TOL scope.
    # When: the shared assertion selects the canonical judge's retained role verdict.
    # Then: numerical PASS is required except the unchanged named control-evidence absence.
    assert_stored_graph_role_passes(judgments, phase, stored_name)


class WhenCalibratedSixScenariosRunOnJaxGrad:
    def should_pass_every_calibrated_graph_role_across_all_six_scenarios(
        self,
        six_scenario_judgments: SixScenarioJudgments,
        graph_case: ScenarioPhaseRef,
    ) -> None:
        # Given: actual jax_grad forward/backward captures judged by the canonical TOL-001 judge.
        phase_judgments = six_scenario_judgments[graph_case.roster_id][graph_case.phase_id]
        # When: every forward and backward role is checked against its golden pack and calibration.
        # Then: key sets close against store/calibration rows and all calibrated roles pass.
        assert_graph_phase_roles(phase_judgments.forward)
        assert_graph_phase_roles(phase_judgments.backward)

    def should_pass_every_calibrated_optimizer_role_across_all_optimizer_scenarios(
        self,
        six_scenario_judgments: SixScenarioJudgments,
        optimizer_case: ScenarioPhaseRef,
    ) -> None:
        # Given: actual JAX optimizer apply captures judged by compare_stored_optimizer_case_roles.
        phase_judgments = six_scenario_judgments[optimizer_case.roster_id][optimizer_case.phase_id]
        # When: key-set closure, exact failures, calibrated roles, and control gaps are checked.
        # Then: zero exact failures, all calibrated roles pass, and no unexpected NoEvidence occurs.
        assert_optimizer_phase_roles(phase_judgments.optimizer)

    def should_close_all_stored_and_observed_scenario_phases_against_tables(
        self,
        six_scenario_judgments: SixScenarioJudgments,
    ) -> None:
        # Given: all six retained BF16 scenario manifests and actual captured JAX phase judgments.
        # When: two-way phase-set equality and missing apply starting-parameters refusal run.
        # Then: neither stored manifests nor captures omit or add phases beyond the tables.
        assert_six_scenario_phase_tables_complete(SOURCE_ROOT, six_scenario_judgments)

    def should_reject_planted_wrong_graph_answer_under_canonical_judge(self) -> None:
        # Given: retained 1b forward goldens with the peak logit halved.
        # When: the canonical graph judge evaluates the planted wrong logits tensor.
        # Then: the canonical judge rejects the corrupted logits role numerically.
        assert_planted_wrong_graph_rejected(SOURCE_ROOT)

    def should_reject_planted_wrong_optimizer_answer_under_canonical_judge(self) -> None:
        # Given: retained 1-adv apply01 optimizer goldens with one corrupted first-moment entry.
        # When: the canonical optimizer judge evaluates the reauthenticated corrupted state.
        # Then: transport checks stay clean and the numeric predicate rejects the wrong moment.
        assert_planted_wrong_optimizer_rejected(SOURCE_ROOT)
