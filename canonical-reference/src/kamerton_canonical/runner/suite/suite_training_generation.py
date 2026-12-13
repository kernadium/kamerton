"""Execute the exact SCEN-001 optimizer timeline and retain typed state material."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import cast, final

from ...configuration import (
    derive_optimizer_state_compatibility,
    optimizer_state_compatibility_sha256,
    plan_parameter_shapes,
)
from ...data_type import FloatTensor
from ...errors import CanonicalReferenceError
from ...optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from ...optimizer.neuron_reset.neuron_reset import NeuronResetRequest, NeuronResetResult
from ...optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from ...optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    optimizer_reset_prng_semantics_id,
)
from ...optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    encode_optimizer_state_artifact,
    payload_identity,
)
from ...optimizer.update.core import OptimizerState, OptimizerStepRequest, OptimizerStepResult
from ...tensorpack import encode_tensorpack
from ..artifacts.artifact_records import optimizer_state_records, parameter_records
from ..artifacts.content_store import object_path_for_sha256
from ..artifacts.phase_artifacts import ScenVariantId
from ..optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
    reset_neurons,
    verify_neuron_reset_event_replay,
)
from ..optimizer_composition.optimizer_reset_material import OptimizerResetAuthority
from ..protocol.initialization_record import (
    TENSORPACK_CONTRACT_ID,
    TENSORPACK_MEDIA_TYPE,
    OrdinaryArtifactReference,
    encode_initialization_record,
    initialization_record,
    initialization_record_sha256,
)
from ..protocol.protocol_records import encode_freeze_selection_json
from ..scenarios.scenario_execution import (
    ScenarioGraphRequest,
    ScenarioTrainingRequest,
    TrainingStepExecution,
    TrainingStepFingerprint,
    execute_training_step,
    training_step_fingerprint,
    verify_phase_composition,
)
from .suite_case_material import CaseInputMaterial, GraphEvidenceMaterial, execute_case_graph

_FROZEN_COHORT = FreezeSelection(update_cohort_ordinals=("531",))
_NEURON_RESET_COORDINATE = ((1, 169),)
_FREEZE_APPLY_NUMBER = 2
_FOUR_APPLY_COUNT = 4


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class EncodedOptimizerState:
    """Carry all three authenticated components of one complete state snapshot."""

    state: OptimizerState
    state_tensorpack_payload: bytes
    ledger: NeuronResetGenerationLedger
    ledger_payload: bytes
    descriptor_payload: bytes


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingInitializationMaterial:
    """Carry the ordinary initialization lineage and first complete state snapshot."""

    initialization_record_payload: bytes
    initialization_record_sha256: str
    optimizer_state: EncodedOptimizerState


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingApplyMaterial:
    """Carry one phase-isolated apply and byte-equal composed execution."""

    apply_number: int
    freeze_selection_payload: bytes
    starting_parameters_payload: bytes
    starting_optimizer_state: EncodedOptimizerState
    graph_evidence: GraphEvidenceMaterial
    result: OptimizerStepResult
    next_parameters_payload: bytes
    next_optimizer_state: EncodedOptimizerState
    composition_fingerprint: TrainingStepFingerprint


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetMaterial:
    """Carry the sole four-apply lifecycle reset and its post-reset state."""

    result: NeuronResetResult
    optimizer_state: EncodedOptimizerState


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingCaseMaterial:
    """Carry one single- or four-apply SCEN-001 training execution."""

    initialization: TrainingInitializationMaterial
    applies: tuple[TrainingApplyMaterial, ...]
    unfreeze_selection_payload: bytes | None
    neuron_reset: NeuronResetMaterial | None


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _encoded_state(
    material: CaseInputMaterial,
    state: OptimizerState,
    ledger: NeuronResetGenerationLedger,
    ledger_payload: bytes,
) -> EncodedOptimizerState:
    configuration = material.definition.graph_configuration
    state_payload = encode_tensorpack(optimizer_state_records(configuration, state))
    compatibility = derive_optimizer_state_compatibility(material.configuration_record)
    descriptor = OptimizerStateArtifact(
        configuration_sha256=material.configuration_digest,
        optimizer_state_compatibility=compatibility,
        optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(compatibility),
        optimizer_variant=state.optimizer_variant,
        parameter_generation_id=state.parameter_generation_id,
        state_tensorpack=payload_identity(state_payload),
        neuron_reset_generation_ledger=payload_identity(ledger_payload),
    )
    return EncodedOptimizerState(
        state=state,
        state_tensorpack_payload=state_payload,
        ledger=ledger,
        ledger_payload=ledger_payload,
        descriptor_payload=encode_optimizer_state_artifact(descriptor),
    )


def _tensorpack_reference(name: str, payload: bytes) -> OrdinaryArtifactReference:
    digest = _sha256(payload)
    return OrdinaryArtifactReference(
        name=name,
        contract_id=TENSORPACK_CONTRACT_ID,
        media_type=TENSORPACK_MEDIA_TYPE,
        path=object_path_for_sha256(digest),
        byte_count=str(len(payload)),
        sha256=digest,
    )


def _initialize_training(material: CaseInputMaterial) -> TrainingInitializationMaterial:
    optimizer = material.optimizer_configuration
    if optimizer is None:
        raise CanonicalReferenceError("training initialization requires an optimizer configuration")
    configuration = material.definition.graph_configuration
    state = create_state(
        graph_configuration=configuration,
        optimizer_configuration=optimizer,
        parameter_registry=material.parameter_registry,
    )
    state_payload = encode_tensorpack(optimizer_state_records(configuration, state))
    record_payload = encode_initialization_record(
        initialization_record(
            configuration=replace(
                material.configuration_record,
                workload_configuration=None,
            ),
            initialization_input=material.definition.initialization_input,
            parameter_tensorpack=_tensorpack_reference(
                "initial_parameters", material.initial_parameters_payload
            ),
            parameter_generation_id=state.parameter_generation_id,
            initial_state_tensorpack_or_null=_tensorpack_reference(
                "initial_optimizer_state_tensorpack", state_payload
            ),
        )
    )
    record_sha256 = initialization_record_sha256(record_payload)
    ledger = create_neuron_reset_generation_ledger_root(record_sha256)
    ledger_payload = encode_neuron_reset_generation_ledger(
        plan_parameter_shapes(configuration), ledger
    )
    return TrainingInitializationMaterial(
        initialization_record_payload=record_payload,
        initialization_record_sha256=record_sha256,
        optimizer_state=_encoded_state(material, state, ledger, ledger_payload),
    )


def _graph_request(
    material: CaseInputMaterial,
    parameters: Mapping[str, FloatTensor],
    apply_number: int,
) -> ScenarioGraphRequest:
    return ScenarioGraphRequest(
        graph_configuration=material.definition.graph_configuration,
        workload_configuration=material.definition.workload_configuration,
        variant_id=cast(ScenVariantId, material.definition.variant_id),
        parameter_registry=parameters,
        input_tensor=material.input_tensor,
        target=material.target,
        numeric_mode=material.numeric_mode,
        batch_identity=(
            f"scen001-{material.definition.roster_id}-{material.numeric_mode}-apply-{apply_number}"
        ),
        configuration_sha256=material.configuration_digest,
    )


def _execute_apply(
    material: CaseInputMaterial,
    *,
    apply_number: int,
    parameters: Mapping[str, FloatTensor],
    starting_state: EncodedOptimizerState,
    freeze_selection: FreezeSelection,
) -> tuple[TrainingApplyMaterial, Mapping[str, FloatTensor], EncodedOptimizerState]:
    optimizer = material.optimizer_configuration
    if optimizer is None:
        raise CanonicalReferenceError("training apply requires an optimizer configuration")
    configuration = material.definition.graph_configuration
    graph_evidence = execute_case_graph(
        material, parameter_registry=parameters, apply_number=apply_number
    )
    graph_execution = graph_evidence.execution
    if graph_execution is None:
        raise CanonicalReferenceError("goldenless graph evidence cannot enter optimizer execution")
    request = ScenarioTrainingRequest(
        graph_request=_graph_request(material, parameters, apply_number),
        optimizer_configuration=optimizer,
        optimizer_state=starting_state.state,
        freeze_selection=freeze_selection,
        phase_context=material.phase_context,
    )
    isolated_result = apply_step(
        graph_configuration=configuration,
        optimizer_configuration=optimizer,
        request=OptimizerStepRequest(
            parameter_registry=parameters,
            gradient_registry=graph_execution.backward_result.gradient_registry,
            optimizer_state=starting_state.state,
            freeze_selection=freeze_selection,
            phase_context=request.phase_context,
        ),
    )
    isolated = TrainingStepExecution(
        graph_phase=graph_execution,
        optimizer_step=isolated_result,
    )
    composed = execute_training_step(request)
    workload = material.definition.workload_configuration
    isolated_fingerprint = training_step_fingerprint(configuration, workload, isolated)
    composed_fingerprint = training_step_fingerprint(configuration, workload, composed)
    verify_phase_composition(isolated_fingerprint, composed_fingerprint)
    next_state = _encoded_state(
        material,
        composed.optimizer_step.optimizer_state,
        starting_state.ledger,
        starting_state.ledger_payload,
    )
    result = TrainingApplyMaterial(
        apply_number=apply_number,
        freeze_selection_payload=encode_freeze_selection_json(configuration, freeze_selection),
        starting_parameters_payload=encode_tensorpack(parameter_records(configuration, parameters)),
        starting_optimizer_state=starting_state,
        graph_evidence=graph_evidence,
        result=composed.optimizer_step,
        next_parameters_payload=encode_tensorpack(
            parameter_records(configuration, composed.optimizer_step.parameter_registry)
        ),
        next_optimizer_state=next_state,
        composition_fingerprint=composed_fingerprint,
    )
    return result, composed.optimizer_step.parameter_registry, next_state


def _reset_neurons(
    material: CaseInputMaterial,
    initialization: TrainingInitializationMaterial,
    parameters: Mapping[str, FloatTensor],
    state: EncodedOptimizerState,
) -> NeuronResetMaterial:
    optimizer = material.optimizer_configuration
    if optimizer is None:
        raise CanonicalReferenceError("neuron reset requires an optimizer configuration")
    authority = OptimizerResetAuthority(
        configuration_payload=material.configuration_payload,
        configuration_byte_count=material.configuration_byte_count,
        configuration_digest=material.configuration_digest,
        initialization_record_payload=initialization.initialization_record_payload,
        initialization_record_byte_count=len(initialization.initialization_record_payload),
        initialization_record_digest=initialization.initialization_record_sha256,
    )
    request = NeuronResetRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=material.configuration_digest,
        current_parameter_generation_id=state.state.parameter_generation_id,
        parameter_seed_identity=(
            f"0x{material.definition.initialization_input.parameter_seed:016x}"
        ),
        selected_coordinates=_NEURON_RESET_COORDINATE,
        neuron_reset_generation_ledger_payload=state.ledger_payload,
        neuron_reset_generation_ledger_sha256=_sha256(state.ledger_payload),
        initialization_event_identity_sha256=initialization.initialization_record_sha256,
        action_identity_sha256=material.configuration_digest,
        policy_identity_sha256=None,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )
    result = reset_neurons(
        authority=authority,
        current=(parameters, state.state),
        request=request,
    )
    verify_neuron_reset_event_replay(
        authority=authority,
        current=(parameters, state.state),
        pre_state_request=request,
        expected_result=result,
    )
    return NeuronResetMaterial(
        result=result,
        optimizer_state=_encoded_state(
            material,
            result.optimizer_state,
            result.neuron_reset_generation_ledger,
            result.neuron_reset_generation_ledger_payload,
        ),
    )


def execute_training_case(material: CaseInputMaterial) -> TrainingCaseMaterial:
    """Execute exactly one adversarial apply or the frozen four-apply timeline."""

    if material.optimizer_configuration is None:
        raise CanonicalReferenceError("graph-only material has no training timeline")
    initialization = _initialize_training(material)
    parameters = material.parameter_registry
    state = initialization.optimizer_state
    apply_count = 1 if material.definition.roster_id == "1-adv" else _FOUR_APPLY_COUNT
    applies: list[TrainingApplyMaterial] = []
    neuron_reset_material: NeuronResetMaterial | None = None
    for apply_number in range(1, apply_count + 1):
        freeze = _FROZEN_COHORT if apply_number == _FREEZE_APPLY_NUMBER else ALL_COHORTS_ACTIVE
        apply_material, parameters, state = _execute_apply(
            material,
            apply_number=apply_number,
            parameters=parameters,
            starting_state=state,
            freeze_selection=freeze,
        )
        applies.append(apply_material)
        if apply_number == _FREEZE_APPLY_NUMBER:
            neuron_reset_material = _reset_neurons(material, initialization, parameters, state)
            parameters = neuron_reset_material.result.parameter_registry
            state = neuron_reset_material.optimizer_state
    unfreeze = (
        encode_freeze_selection_json(material.definition.graph_configuration, ALL_COHORTS_ACTIVE)
        if apply_count == _FOUR_APPLY_COUNT
        else None
    )
    return TrainingCaseMaterial(
        initialization=initialization,
        applies=tuple(applies),
        unfreeze_selection_payload=unfreeze,
        neuron_reset=neuron_reset_material,
    )


__all__ = [
    "EncodedOptimizerState",
    "NeuronResetMaterial",
    "TrainingApplyMaterial",
    "TrainingCaseMaterial",
    "TrainingInitializationMaterial",
    "execute_training_case",
]
