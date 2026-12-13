"""Collect the fixed diagnostic recipes without selecting tolerances or qualification."""

from typing import cast

from ...errors import CanonicalReferenceError
from ..artifacts.phase_artifacts import ScenVariantId
from ..suite.suite_case_material import CaseInputMaterial
from .tolerance_collection_records import (
    COLLECTED_TOLERANCE_PROFILES,
    CollectedTolerancePhase,
    material_input_identities,
    material_input_payloads,
)
from .tolerance_state_collection import collect_training_phase
from .tolerance_trajectory import (
    ToleranceTrajectoryInputs,
    evaluate_reference_trajectory,
    evaluate_tolerance_trajectory,
)
from .tolerance_variants import (
    ToleranceEvaluationSelection,
    evaluate_reference_baseline,
    evaluate_tolerance_variant,
    tolerance_graph_records,
)


def _graph_profiles(material: CaseInputMaterial) -> tuple[CollectedTolerancePhase, ...]:
    collected: list[CollectedTolerancePhase] = []
    for profile in COLLECTED_TOLERANCE_PROFILES:
        batch = f"scen001-{material.definition.roster_id}-{material.numeric_mode}-phase-1"
        graph = (
            evaluate_reference_baseline(
                material.configuration_record,
                material.parameter_registry,
                material.input_tensor,
                material.target,
                batch,
            )
            if profile == "H2"
            else evaluate_tolerance_variant(
                material.configuration_record,
                material.parameter_registry,
                material.input_tensor,
                material.target,
                ToleranceEvaluationSelection(profile, batch),
            )
        )
        collected.append(
            CollectedTolerancePhase(
                profile,
                "phase01",
                (
                    (
                        "graph",
                        tolerance_graph_records(
                            material.configuration_record,
                            graph,
                            variant_id=cast(ScenVariantId, material.definition.variant_id),
                        ),
                    ),
                ),
                material_input_identities(material),
                tuple(("input." + name, raw) for name, raw in material_input_payloads(material)),
            )
        )
    return tuple(collected)


def collect_tolerance_case(
    material: CaseInputMaterial,
    trajectory: ToleranceTrajectoryInputs | None,
) -> tuple[CollectedTolerancePhase, ...]:
    """Run every predeclared recipe with own caches/state; no expected outputs are inputs."""
    if material.numeric_mode not in ("bf16", "fp32"):
        raise CanonicalReferenceError(
            "fixed-profile collection requires an exact BF16 or FP32 case"
        )
    if trajectory is None:
        if material.optimizer_configuration is not None or material.definition.roster_id not in (
            "1a",
            "1b",
        ):
            raise CanonicalReferenceError("fixed-profile graph-only case inventory differs")
        return _graph_profiles(material)
    if trajectory.material is not material:
        raise CanonicalReferenceError("fixed-profile trajectory belongs to another case")
    collected: list[CollectedTolerancePhase] = []
    for profile in COLLECTED_TOLERANCE_PROFILES:
        steps = (
            evaluate_reference_trajectory(trajectory)
            if profile == "H2"
            else evaluate_tolerance_trajectory(trajectory, profile)
        )
        collected.extend(collect_training_phase(material, profile, step) for step in steps)
    return tuple(collected)
