"""Retain diagnostic applies through existing state, phase and TensorPack owners."""

import hashlib
from dataclasses import replace
from typing import cast

from ...errors import CanonicalReferenceError
from ...tensorpack import TensorPackResourceBudget, decode_tensorpack, encode_tensorpack
from ..artifacts.artifact_records import gradient_records, parameter_records
from ..artifacts.phase_artifacts import ScenVariantId
from ..optimizer_composition.optimizer_composition import validate_optimizer_state
from ..protocol.protocol_records import encode_freeze_selection_json
from ..suite.suite_case_material import CaseInputMaterial
from .tolerance_collection_records import (
    CollectedTolerancePhase,
    CollectedToleranceProfile,
    material_input_identities,
    material_input_payloads,
)
from .tolerance_trajectory import ToleranceTrajectoryApply
from .tolerance_variants import tolerance_graph_records


def _state_payloads(
    material: CaseInputMaterial, step: ToleranceTrajectoryApply
) -> tuple[tuple[str, bytes], ...]:
    state = step.state
    payloads: tuple[tuple[str, bytes], ...] = (
        ("state", state.state_tensorpack_payload),
        ("descriptor", state.descriptor_payload),
        ("ledger", state.ledger_payload),
    )
    if step.reset is not None:
        reset, after = step.reset
        payloads += (
            ("reset_event", reset.event_payload),
            (
                "reset_parameters",
                encode_tensorpack(
                    parameter_records(
                        material.definition.graph_configuration, reset.parameter_registry
                    )
                ),
            ),
            ("reset_state", after.state_tensorpack_payload),
            ("reset_descriptor", after.descriptor_payload),
            ("reset_ledger", after.ledger_payload),
        )
    return payloads


def collect_training_phase(
    material: CaseInputMaterial,
    profile: CollectedToleranceProfile,
    step: ToleranceTrajectoryApply,
) -> CollectedTolerancePhase:
    """Collect the typed own-state apply without re-running its state serialization checks."""
    model, optimizer = material.definition.graph_configuration, material.optimizer_configuration
    if optimizer is None:
        raise CanonicalReferenceError("fixed-profile training phase requires its optimizer")
    first, second = validate_optimizer_state(
        graph_configuration=model,
        optimizer_configuration=optimizer,
        parameter_registry=step.parameters,
        optimizer_state=step.state.state,
    )
    moments = tuple(
        replace(record, name=record.name + "." + suffix)
        for suffix, registry in (("first_moment", first), ("second_moment", second))
        for record in parameter_records(model, registry)
    )
    payload = step.state.state_tensorpack_payload
    cohort = decode_tensorpack(
        payload,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=len(payload),
            maximum_total_payload_byte_count=len(payload),
            maximum_tensor_count=1024,
        ),
    )
    return CollectedTolerancePhase(
        profile,
        f"apply{step.apply_number:02d}",
        (
            (
                "graph",
                tolerance_graph_records(
                    material.configuration_record,
                    step.graph,
                    variant_id=cast(ScenVariantId, material.definition.variant_id),
                ),
            ),
            ("masters", parameter_records(model, step.parameters)),
            ("moments", moments),
            ("cohort", cohort),
        ),
        material_input_identities(material) + _apply_inputs(material, step),
        _state_payloads(material, step)
        + tuple(
            ("input." + name, raw)
            for name, raw in (
                *material_input_payloads(material),
                *_apply_input_payloads(material, step),
            )
        ),
    )


def _apply_inputs(
    material: CaseInputMaterial, step: ToleranceTrajectoryApply
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (role, hashlib.sha256(payload).hexdigest())
        for role, payload in _apply_input_payloads(material, step)
    )


def _apply_input_payloads(
    material: CaseInputMaterial, step: ToleranceTrajectoryApply
) -> tuple[tuple[str, bytes], ...]:
    """Keep each profile's own starting state, freeze selection and supplied gradients."""
    model = material.definition.graph_configuration
    return (
        (
            "starting_parameters",
            encode_tensorpack(parameter_records(model, step.starting_parameters)),
        ),
        ("starting_state", step.starting_state.state_tensorpack_payload),
        ("starting_descriptor", step.starting_state.descriptor_payload),
        ("starting_ledger", step.starting_state.ledger_payload),
        ("freeze", encode_freeze_selection_json(model, step.freeze_selection)),
        (
            "supplied_gradients",
            encode_tensorpack(
                gradient_records(model, step.graph.backward.gradient_registry.entries)
            ),
        ),
    )
