"""Six-scenario BF16 qualification for the unified JAX-exported python_iree route.

Each scenario's StableHLO modules are exported from kamerton_jax via a clean subprocess
boundary, compiled by IREE 3.14.0 for local-task CPU or physical HIP, executed with
HAL staging-buffer readback, and judged by kamerton_canonical against retained goldens.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
from kamerton_python_test_support.graph_qualification import (
    SCENARIO_ROSTER_IDS,
    ScenarioPhaseRef,
    SixScenarioJudgments,
    assert_graph_phase_roles,
    assert_optimizer_phase_roles,
    assert_planted_wrong_graph_rejected,
    assert_planted_wrong_optimizer_rejected,
    assert_six_scenario_phase_tables_complete,
    parametrize_six_scenario_roles,
)

from engine.qualification.jax_exported_qualification_support import (
    CPU_ROUTE,
    GPU_ROUTE,
    capture_and_judge_exported_scenario,
    compile_scenario_for_hip_gfx1151_aot,
    export_scenario_stablehlo_bundle,
    iree_route_runtime,
)
from kamerton_iree.engine.jax_exported import ExportedScenarioManifest

SOURCE_ROOT = Path(__file__).resolve().parents[6]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    parametrize_six_scenario_roles(metafunc, SOURCE_ROOT)


@pytest.fixture(scope="module")
def exported_manifests(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, ExportedScenarioManifest]:
    bundle_root = tmp_path_factory.mktemp("iree-jax-exported-bundles")
    return {
        roster_id: export_scenario_stablehlo_bundle(SOURCE_ROOT, roster_id, bundle_root / roster_id)
        for roster_id in SCENARIO_ROSTER_IDS
    }


@pytest.fixture(
    scope="module",
    params=(
        pytest.param(GPU_ROUTE, marks=pytest.mark.rocm, id="hip"),
        pytest.param(CPU_ROUTE, id="cpu-local-task"),
    ),
)
def exported_six_scenario_judgments(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    exported_manifests: dict[str, ExportedScenarioManifest],
) -> SixScenarioJudgments:
    route: Mapping[str, str] = request.param
    evidence = tmp_path_factory.mktemp("iree-jax-exported-six-" + route["backend_id"])
    with iree_route_runtime(route, log_device=True):
        return {
            roster_id: capture_and_judge_exported_scenario(
                SOURCE_ROOT, evidence, roster_id, exported_manifests[roster_id]
            )
            for roster_id in SCENARIO_ROSTER_IDS
        }


@pytest.mark.parametrize(
    "roster_id",
    SCENARIO_ROSTER_IDS,
    ids=("1a", "1b", "1-adv", "2a", "2b", "3"),
)
def test_should_compile_exported_modules_for_hip_gfx1151_when_aot_is_invoked(
    exported_manifests: dict[str, ExportedScenarioManifest],
    roster_id: str,
) -> None:
    # Given: one scenario's authenticated JAX-exported StableHLO graph and optimizer bundle.
    manifest = exported_manifests[roster_id]
    # When: IREE 3.14.0 compiles every module AOT for AMD gfx1151 (preserving f64 on Q8).
    compiled = compile_scenario_for_hip_gfx1151_aot(manifest)
    # Then: every graph (forward, loss, backward) and optimizer module emits a nonempty HIP VMFB.
    expected_count = 3 + (
        1 + len(manifest.optimizer_parameters) if manifest.optimizer_advance else 0
    )
    assert len(compiled) == expected_count
    assert all(len(payload) > 0 for payload in compiled.values())


def test_should_pass_calibrated_graph_roles_when_jax_exported_iree_scenarios_run(
    exported_six_scenario_judgments: SixScenarioJudgments,
    graph_case: ScenarioPhaseRef,
) -> None:
    # Given: forward and backward captures from the unified JAX-exported IREE route.
    phase_judgments = exported_six_scenario_judgments[graph_case.roster_id][graph_case.phase_id]
    # When: every forward and backward role is checked against its golden pack and calibration.
    # Then: key sets close against store/calibration rows and all calibrated roles pass.
    assert_graph_phase_roles(phase_judgments.forward)
    assert_graph_phase_roles(phase_judgments.backward)


def test_should_pass_calibrated_optimizer_roles_when_jax_exported_iree_scenarios_run(
    exported_six_scenario_judgments: SixScenarioJudgments,
    optimizer_case: ScenarioPhaseRef,
) -> None:
    # Given: optimizer apply captures from the unified JAX-exported IREE route.
    phase_judgments = exported_six_scenario_judgments[optimizer_case.roster_id][
        optimizer_case.phase_id
    ]
    # When: key-set closure, exact failures, calibrated roles, and control gaps are checked.
    # Then: zero exact failures, all calibrated roles pass, and no unexpected NoEvidence occurs.
    assert_optimizer_phase_roles(phase_judgments.optimizer)


def test_should_close_all_stored_and_observed_phases_when_jax_exported_iree_tables_run(
    exported_six_scenario_judgments: SixScenarioJudgments,
) -> None:
    # Given: all six retained BF16 scenario manifests and unified JAX-exported IREE captures.
    # When: two-way phase-set equality and registered calibration-row closure run.
    # Then: neither stored manifests nor captures omit or add phases beyond the tables.
    assert_six_scenario_phase_tables_complete(SOURCE_ROOT, exported_six_scenario_judgments)


def test_should_reject_planted_corrupted_stores_when_canonical_judges_run() -> None:
    # Given: retained 1b forward and 1-adv apply01 optimizer goldens with planted faults.
    # When: the canonical graph and optimizer judges evaluate the corrupted stores.
    # Then: both planted-fault controls fail numerically.
    assert_planted_wrong_graph_rejected(SOURCE_ROOT)
    assert_planted_wrong_optimizer_rejected(SOURCE_ROOT)
