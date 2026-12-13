"""Persist SCEN-001 training artifacts in exact lifecycle and lineage order."""

from __future__ import annotations

import hashlib

from ...errors import CanonicalReferenceError
from ...tensorpack import encode_tensorpack
from ..artifacts.artifact_records import parameter_records
from ..protocol.artifact_identity import ArtifactReference
from ..protocol.initialization_record import INITIALIZATION_CONTRACT_ID
from .suite_artifact_writer import (
    OPTIMIZER_STATE_CONTRACT,
    PROTOCOL_CONTRACT,
    SuiteObjectWriter,
    add_graph_evidence,
    add_json,
    add_tensorpack,
)
from .suite_case_material import CaseInputMaterial
from .suite_training_generation import (
    EncodedOptimizerState,
    TrainingApplyMaterial,
    TrainingCaseMaterial,
)

type TrainingBaseReferences = tuple[
    ArtifactReference,
    ArtifactReference,
    ArtifactReference,
    ArtifactReference,
]
_FOUR_APPLY_COUNT = 4


def _add_state(
    writer: SuiteObjectWriter,
    artifacts: dict[str, ArtifactReference],
    prefix: str,
    encoded: EncodedOptimizerState,
    *inputs: ArtifactReference,
) -> tuple[ArtifactReference, ArtifactReference, ArtifactReference]:
    tensorpack = add_tensorpack(
        writer,
        artifacts,
        f"{prefix}_optimizer_state_tensorpack",
        encoded.state_tensorpack_payload,
        *inputs,
    )
    ledger = add_json(
        writer,
        artifacts,
        f"{prefix}_neuron_reset_ledger",
        encoded.ledger_payload,
        OPTIMIZER_STATE_CONTRACT,
        *inputs,
    )
    descriptor = add_json(
        writer,
        artifacts,
        f"{prefix}_optimizer_state",
        encoded.descriptor_payload,
        OPTIMIZER_STATE_CONTRACT,
        tensorpack,
        ledger,
        *inputs,
    )
    return tensorpack, ledger, descriptor


def _alias(
    artifacts: dict[str, ArtifactReference], source_role: str, destination_role: str
) -> None:
    source = artifacts[source_role]
    artifacts[destination_role] = ArtifactReference(
        role=destination_role,
        path=source.path,
        contract_id=source.contract_id,
        media_type=source.media_type,
        byte_count=source.byte_count,
        sha256=source.sha256,
        provenance=source.provenance,
    )


def _checked_alias(
    artifacts: dict[str, ArtifactReference],
    source_role: str,
    destination_role: str,
    payload: bytes,
) -> ArtifactReference:
    source = artifacts[source_role]
    if source.sha256 != hashlib.sha256(payload).hexdigest() or source.byte_count != str(
        len(payload)
    ):
        raise CanonicalReferenceError("starting artifact bytes disagree with their prior source")
    _alias(artifacts, source_role, destination_role)
    return artifacts[destination_role]


def _starting_source_roles(apply_number: int) -> tuple[str, str, str, str]:
    match apply_number:
        case 1:
            return (
                "initial_parameters",
                "initial_optimizer_state_tensorpack",
                "initial_neuron_reset_ledger",
                "initial_optimizer_state",
            )
        case 2:
            prefix = "apply01_next"
        case 3:
            prefix = "reset"
        case 4:
            prefix = "apply03_next"
        case _:
            raise CanonicalReferenceError("training apply number is outside SCEN-001")
    return (
        f"{prefix}_parameters",
        f"{prefix}_optimizer_state_tensorpack",
        f"{prefix}_neuron_reset_ledger",
        f"{prefix}_optimizer_state",
    )


def _add_composition_aliases(
    artifacts: dict[str, ArtifactReference], apply: TrainingApplyMaterial
) -> None:
    prefix = f"apply{apply.apply_number:02d}"
    suffixes = (
        "expected_activation_cache",
        "expected_forward",
        "expected_forward_pre_round",
        "expected_backward",
        "expected_backward_pre_round",
        "next_parameters",
        "next_optimizer_state",
        "next_optimizer_state_tensorpack",
    )
    for suffix in suffixes:
        source_role = f"{prefix}_{suffix}"
        if source_role in artifacts:
            destination = f"{prefix}_composed_{suffix.removeprefix('expected_')}"
            _alias(artifacts, source_role, destination)


def _add_initialization(
    writer: SuiteObjectWriter,
    artifacts: dict[str, ArtifactReference],
    training: TrainingCaseMaterial,
    base: TrainingBaseReferences,
) -> None:
    configuration, _, _, initial_parameters = base
    initialization = training.initialization
    state = initialization.optimizer_state
    state_tensorpack = add_tensorpack(
        writer,
        artifacts,
        "initial_optimizer_state_tensorpack",
        state.state_tensorpack_payload,
        configuration,
        initial_parameters,
    )
    initialization_record = add_json(
        writer,
        artifacts,
        "initialization_record",
        initialization.initialization_record_payload,
        INITIALIZATION_CONTRACT_ID,
        configuration,
        initial_parameters,
        state_tensorpack,
    )
    ledger = add_json(
        writer,
        artifacts,
        "initial_neuron_reset_ledger",
        state.ledger_payload,
        OPTIMIZER_STATE_CONTRACT,
        initialization_record,
    )
    add_json(
        writer,
        artifacts,
        "initial_optimizer_state",
        state.descriptor_payload,
        OPTIMIZER_STATE_CONTRACT,
        state_tensorpack,
        ledger,
    )


def _add_apply(
    writer: SuiteObjectWriter,
    artifacts: dict[str, ArtifactReference],
    apply: TrainingApplyMaterial,
    base: TrainingBaseReferences,
) -> None:
    configuration, effective_input, effective_target, _ = base
    prefix = f"apply{apply.apply_number:02d}"
    parameter_source, tensorpack_source, ledger_source, state_source = _starting_source_roles(
        apply.apply_number
    )
    starting_parameters = _checked_alias(
        artifacts,
        parameter_source,
        f"{prefix}_starting_parameters",
        apply.starting_parameters_payload,
    )
    _checked_alias(
        artifacts,
        tensorpack_source,
        f"{prefix}_starting_optimizer_state_tensorpack",
        apply.starting_optimizer_state.state_tensorpack_payload,
    )
    _checked_alias(
        artifacts,
        ledger_source,
        f"{prefix}_starting_neuron_reset_ledger",
        apply.starting_optimizer_state.ledger_payload,
    )
    starting_state = _checked_alias(
        artifacts,
        state_source,
        f"{prefix}_starting_optimizer_state",
        apply.starting_optimizer_state.descriptor_payload,
    )
    freeze = add_json(
        writer,
        artifacts,
        f"{prefix}_freeze_selection",
        apply.freeze_selection_payload,
        PROTOCOL_CONTRACT,
        configuration,
        starting_parameters,
        starting_state,
    )
    add_graph_evidence(
        writer,
        artifacts,
        apply.graph_evidence,
        prefix,
        configuration,
        effective_input,
        effective_target,
        starting_parameters,
    )
    gradient = artifacts[f"{prefix}_expected_gradient_snapshot"]
    next_parameters = add_tensorpack(
        writer,
        artifacts,
        f"{prefix}_next_parameters",
        apply.next_parameters_payload,
        configuration,
        starting_parameters,
        starting_state,
        gradient,
        freeze,
    )
    _add_state(
        writer,
        artifacts,
        f"{prefix}_next",
        apply.next_optimizer_state,
        configuration,
        starting_parameters,
        starting_state,
        gradient,
        freeze,
        next_parameters,
    )
    _add_composition_aliases(artifacts, apply)


def _add_neuron_reset(
    writer: SuiteObjectWriter,
    artifacts: dict[str, ArtifactReference],
    material: CaseInputMaterial,
    training: TrainingCaseMaterial,
    base: TrainingBaseReferences,
) -> None:
    if training.unfreeze_selection_payload is None or training.neuron_reset is None:
        raise CanonicalReferenceError("four-apply case omitted unfreeze or neuron reset material")
    configuration, _, _, _ = base
    apply2_parameters = artifacts["apply02_next_parameters"]
    apply2_state = artifacts["apply02_next_optimizer_state"]
    unfreeze = add_json(
        writer,
        artifacts,
        "after_apply02_unfreeze_selection",
        training.unfreeze_selection_payload,
        PROTOCOL_CONTRACT,
        configuration,
        apply2_parameters,
        apply2_state,
    )
    neuron_reset = training.neuron_reset
    event = add_json(
        writer,
        artifacts,
        "neuron_reset_event",
        neuron_reset.result.event_payload,
        PROTOCOL_CONTRACT,
        configuration,
        apply2_parameters,
        apply2_state,
        unfreeze,
    )
    reset_parameters = add_tensorpack(
        writer,
        artifacts,
        "reset_parameters",
        encode_tensorpack(
            parameter_records(
                material.definition.graph_configuration,
                neuron_reset.result.parameter_registry,
            )
        ),
        configuration,
        apply2_parameters,
        apply2_state,
        event,
    )
    _add_state(
        writer,
        artifacts,
        "reset",
        neuron_reset.optimizer_state,
        configuration,
        apply2_state,
        event,
        reset_parameters,
    )


def add_training_artifacts(
    writer: SuiteObjectWriter,
    artifacts: dict[str, ArtifactReference],
    material: CaseInputMaterial,
    training: TrainingCaseMaterial,
    base: TrainingBaseReferences,
) -> None:
    """Emit initialization and apply evidence in the exact stamped event order."""

    _add_initialization(writer, artifacts, training, base)
    if len(training.applies) == 1:
        _add_apply(writer, artifacts, training.applies[0], base)
        return
    if len(training.applies) != _FOUR_APPLY_COUNT:
        raise CanonicalReferenceError("training timeline must contain one or four applies")
    _add_apply(writer, artifacts, training.applies[0], base)
    _add_apply(writer, artifacts, training.applies[1], base)
    _add_neuron_reset(writer, artifacts, material, training, base)
    _add_apply(writer, artifacts, training.applies[2], base)
    _add_apply(writer, artifacts, training.applies[3], base)


__all__ = ["TrainingBaseReferences", "add_training_artifacts"]
