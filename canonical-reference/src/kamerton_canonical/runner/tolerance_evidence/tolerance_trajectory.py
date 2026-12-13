"""Private finite SCEN trajectories using existing owners and saved reset inputs."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import cast

from ...configuration import plan_parameter_shapes
from ...data_type import FloatTensor
from ...engine.initialization import NeuronResetSliceAddress, NeuronResetWeightSlices
from ...errors import CanonicalReferenceError
from ...kernels.tolerance_arithmetic import ToleranceProfile, require_tolerance_profile
from ...optimizer.cohorts import FreezeSelection
from ...optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
    OptimizerNeuronResetPorts,
    reset_neurons,
)
from ...optimizer.neuron_reset.neuron_reset_event import (
    NeuronResetEventSlice,
    decode_neuron_reset_event,
)
from ...optimizer.neuron_reset.neuron_reset_material import reset_slice_sha256
from ...optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OPTIMIZER_RESET_PROVIDER_IDENTITY,
    OPTIMIZER_RESET_ROUTE_IDENTITY,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSelection,
    optimizer_parameter_specifications,
    optimizer_reset_prng_semantics_id,
)
from ...optimizer.state_persistence.state_artifact import payload_identity
from ...optimizer.state_persistence.state_codec import OptimizerStateArtifactPayloads
from ...optimizer.update.core import OptimizerStepRequest
from ..optimizer_composition.optimizer_composition import apply_step, load_optimizer_state
from ..optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from ..optimizer_composition.optimizer_reset_material import (
    OptimizerResetAuthority,
    _CanonicalOptimizerResetMaterialProvider,
    _close_slice_sources,
    _slice_material,
    canonical_optimizer_reset_material_provider,
)
from ..protocol.protocol_records import decode_freeze_selection_json
from ..suite.suite_case_material import CaseInputMaterial
from ..suite.suite_training_generation import (
    _FOUR_APPLY_COUNT,
    _FREEZE_APPLY_NUMBER,
    EncodedOptimizerState,
    TrainingInitializationMaterial,
    _encoded_state,
)
from .tolerance_variants import (
    ToleranceEvaluationSelection,
    ToleranceGraphEvaluation,
    evaluate_reference_baseline,
    evaluate_tolerance_variant,
    tolerance_graph_records,
)

__all__ = (
    "RetainedResetProvider",
    "ToleranceTrajectoryApply",
    "ToleranceTrajectoryInputs",
    "evaluate_reference_trajectory",
    "evaluate_tolerance_trajectory",
    "prepare_tolerance_trajectory",
    "tolerance_graph_records",
)


@dataclass(frozen=True, slots=True)
class RetainedResetProvider:
    """Adapt authenticated unchanged stored slices; never sample or borrow an event epoch."""

    authority: _CanonicalOptimizerResetMaterialProvider
    event_slice: NeuronResetEventSlice
    saved_slices: NeuronResetWeightSlices

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        request, _ = self.authority._authenticated_request(request)
        source = self.event_slice
        selection = OptimizerResetSelection(
            block_number=source.block_number,
            intermediate_index=source.intermediate_index,
            update_cohort_ordinal=source.update_cohort_ordinal,
            neuron_reset_generation=source.neuron_reset_generation,
        )
        address = self.saved_slices.slice_address
        if request.selections != (selection,) or (
            address.block_number,
            address.intermediate_index,
            address.neuron_reset_generation,
        ) != (source.block_number, source.intermediate_index, source.neuron_reset_generation):
            raise CanonicalReferenceError("fixed-profile saved reset selection/generation differs")
        material = _slice_material(
            specifications=optimizer_parameter_specifications(self.authority.parameter_plan),
            selection=selection,
            materialized=self.saved_slices,
        )
        observed = (
            reset_slice_sha256(
                material.up_projection_row.parameter_name, self.saved_slices.up_projection_row
            ),
            reset_slice_sha256(
                material.gate_projection_row.parameter_name, self.saved_slices.gate_projection_row
            ),
            reset_slice_sha256(
                material.down_projection_column.parameter_name,
                self.saved_slices.down_projection_column,
            ),
        )
        expected = (
            source.up_projection_row_sha256,
            source.gate_projection_row_sha256,
            source.down_projection_column_sha256,
        )
        if observed != expected:
            _close_slice_sources(material)
            raise CanonicalReferenceError(
                "fixed-profile saved reset bytes differ from original event hashes"
            )
        return OptimizerResetMaterialResult(
            request=request,
            provider_identity=OPTIMIZER_RESET_PROVIDER_IDENTITY,
            seed_identity=request.parameter_seed_identity,
            route_identity=OPTIMIZER_RESET_ROUTE_IDENTITY,
            initialization_lineage_identity_sha256=request.initialization_lineage_identity_sha256,
            slices=(material,),
        )


@dataclass(frozen=True, slots=True)
class ToleranceTrajectoryInputs:
    """Retain exact initial material plus the fixed original reset provider."""

    material: CaseInputMaterial
    initialization: TrainingInitializationMaterial
    reset_provider: RetainedResetProvider | None
    freeze_selections: tuple[FreezeSelection, ...]


def _saved_reset_provider(
    material: CaseInputMaterial,
    payloads: Mapping[str, bytes],
    reset_parameters: Mapping[str, FloatTensor],
) -> RetainedResetProvider:
    initial = payloads["initialization_record"]
    authority = OptimizerResetAuthority(
        configuration_payload=material.configuration_payload,
        configuration_byte_count=material.configuration_byte_count,
        configuration_digest=material.configuration_digest,
        initialization_record_payload=initial,
        initialization_record_byte_count=len(initial),
        initialization_record_digest=hashlib.sha256(initial).hexdigest(),
    )
    event_bytes = payloads["neuron_reset_event"]
    event = decode_neuron_reset_event(
        material.definition.graph_configuration,
        event_bytes,
        parameter_seed_identity=f"0x{material.definition.initialization_input.parameter_seed:016x}",
        expected_byte_count=len(event_bytes),
        expected_sha256=hashlib.sha256(event_bytes).hexdigest(),
    )
    if len(event.selected_slices) != 1:
        raise CanonicalReferenceError(
            "fixed-profile saved reset requires the sole original selection"
        )
    selected = event.selected_slices[0]
    prefix = f"blocks.{selected.block_number:08d}"
    slices = NeuronResetWeightSlices(
        slice_address=NeuronResetSliceAddress(
            block_number=selected.block_number,
            intermediate_index=selected.intermediate_index,
            neuron_reset_generation=selected.neuron_reset_generation,
        ),
        up_projection_row=reset_parameters[prefix + ".up_projection.weight"][
            selected.intermediate_index
        ],
        gate_projection_row=reset_parameters[prefix + ".gate_projection.weight"][
            selected.intermediate_index
        ],
        down_projection_column=reset_parameters[prefix + ".down_projection.weight"][
            :, selected.intermediate_index
        ],
    )
    provider = cast(
        _CanonicalOptimizerResetMaterialProvider,
        canonical_optimizer_reset_material_provider(authority=authority),
    )
    return RetainedResetProvider(provider, selected, slices)


def prepare_tolerance_trajectory(
    material: CaseInputMaterial,
    payloads: Mapping[str, bytes],
    reset_parameters: Mapping[str, FloatTensor] | None,
) -> ToleranceTrajectoryInputs:
    """Join already authenticated saved bytes using existing state/lineage decoding owners."""
    if material.numeric_mode not in ("bf16", "fp32") or material.definition.roster_id not in (
        "1-adv",
        "2a",
        "2b",
        "3",
    ):
        raise CanonicalReferenceError(
            "fixed-profile trajectory requires a selected BF16 or FP32 training case"
        )
    apply_count = 1 if material.definition.roster_id == "1-adv" else _FOUR_APPLY_COUNT
    expected_roles = tuple(
        f"apply{number:02d}_freeze_selection" for number in range(1, apply_count + 1)
    )
    if {role for role in payloads if role.endswith("_freeze_selection")} != set(expected_roles):
        raise CanonicalReferenceError("fixed-profile saved freeze phase inventory differs")
    freezes = tuple(
        decode_freeze_selection_json(
            material.definition.graph_configuration,
            payloads[role],
            expected_byte_count=len(payloads[role]),
            expected_sha256=hashlib.sha256(payloads[role]).hexdigest(),
        )
        for role in expected_roles
    )
    has_reset = apply_count == _FOUR_APPLY_COUNT
    if has_reset != (reset_parameters is not None) or has_reset != (
        "neuron_reset_event" in payloads
    ):
        raise CanonicalReferenceError(
            "fixed-profile saved reset presence differs from the selected case"
        )
    loaded = load_optimizer_state(
        configuration_payload=material.configuration_payload,
        configuration_byte_count=material.configuration_byte_count,
        configuration_digest=material.configuration_digest,
        parameter_registry=material.parameter_registry,
        payloads=OptimizerStateArtifactPayloads(
            descriptor_bytes=payloads["initial_optimizer_state"],
            state_tensorpack_bytes=payloads["initial_optimizer_state_tensorpack"],
            neuron_reset_generation_ledger_bytes=payloads["initial_neuron_reset_ledger"],
        ),
        descriptor_identity=payload_identity(payloads["initial_optimizer_state"]),
    )
    initial = payloads["initialization_record"]
    if (
        loaded.neuron_reset_generation_ledger.initialization_event_identity_sha256
        != hashlib.sha256(initial).hexdigest()
    ):
        raise CanonicalReferenceError("fixed-profile initial state/initialization lineage differs")
    initialization = TrainingInitializationMaterial(
        initialization_record_payload=initial,
        initialization_record_sha256=hashlib.sha256(initial).hexdigest(),
        optimizer_state=EncodedOptimizerState(
            state=loaded.optimizer_state,
            state_tensorpack_payload=payloads["initial_optimizer_state_tensorpack"],
            ledger=loaded.neuron_reset_generation_ledger,
            ledger_payload=payloads["initial_neuron_reset_ledger"],
            descriptor_payload=payloads["initial_optimizer_state"],
        ),
    )
    return ToleranceTrajectoryInputs(
        material,
        initialization,
        _saved_reset_provider(material, payloads, reset_parameters)
        if reset_parameters is not None
        else None,
        freezes,
    )


@dataclass(frozen=True, slots=True)
class ToleranceTrajectoryApply:
    """One actual graph and once-applied candidate before any following reset."""

    apply_number: int
    graph: ToleranceGraphEvaluation
    parameters: Mapping[str, FloatTensor]
    state: EncodedOptimizerState
    starting_parameters: Mapping[str, FloatTensor]
    starting_state: EncodedOptimizerState
    freeze_selection: FreezeSelection
    reset: tuple[NeuronResetResult, EncodedOptimizerState] | None = None


def _reset_trajectory(
    inputs: ToleranceTrajectoryInputs,
    current: tuple[Mapping[str, FloatTensor], EncodedOptimizerState],
) -> tuple[NeuronResetResult, EncodedOptimizerState]:
    material = inputs.material
    parameters, state = current
    optimizer = material.optimizer_configuration
    provider = inputs.reset_provider
    if optimizer is None or provider is None:
        raise CanonicalReferenceError("fixed-profile trajectory reset lacks its optimizer")
    request = NeuronResetRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=material.configuration_digest,
        current_parameter_generation_id=state.state.parameter_generation_id,
        parameter_seed_identity=f"0x{material.definition.initialization_input.parameter_seed:016x}",
        selected_coordinates=(
            (provider.event_slice.block_number, provider.event_slice.intermediate_index),
        ),
        neuron_reset_generation_ledger_payload=state.ledger_payload,
        neuron_reset_generation_ledger_sha256=hashlib.sha256(state.ledger_payload).hexdigest(),
        initialization_event_identity_sha256=inputs.initialization.initialization_record_sha256,
        action_identity_sha256=material.configuration_digest,
        policy_identity_sha256=None,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )
    result = reset_neurons(
        parameter_plan=plan_parameter_shapes(material.definition.graph_configuration),
        optimizer_configuration=optimizer,
        current=(parameters, state.state),
        request=request,
        ports=OptimizerNeuronResetPorts(
            parameter_registry_port=canonical_optimizer_parameter_registry_port(),
            reset_material_provider=provider,
        ),
    )
    encoded = _encoded_state(
        material,
        result.optimizer_state,
        result.neuron_reset_generation_ledger,
        result.neuron_reset_generation_ledger_payload,
    )
    return result, encoded


def _trajectory_scope(
    inputs: ToleranceTrajectoryInputs,
) -> None:
    material = inputs.material
    optimizer = material.optimizer_configuration
    if (
        material.definition.roster_id not in ("1-adv", "2a", "2b", "3")
        or material.numeric_mode not in ("bf16", "fp32")
        or optimizer is None
        or optimizer.optimizer_variant != material.definition.optimizer_variant
    ):
        raise CanonicalReferenceError(
            "fixed-profile trajectory differs from its selected training case"
        )
    expected_count = 1 if material.definition.roster_id == "1-adv" else _FOUR_APPLY_COUNT
    if len(inputs.freeze_selections) != expected_count or (
        (inputs.reset_provider is not None) != (expected_count == _FOUR_APPLY_COUNT)
    ):
        raise CanonicalReferenceError(
            "fixed-profile trajectory phase/reset inventory is incomplete"
        )


def evaluate_tolerance_trajectory(
    inputs: ToleranceTrajectoryInputs,
    profile: ToleranceProfile | None,
) -> tuple[ToleranceTrajectoryApply, ...]:
    """Own each cache/state; T uses H2 binary64 between stores while A/P/F keep FP32 steps."""
    if profile is not None:
        require_tolerance_profile(profile)
    return _evaluate_trajectory(inputs, profile, high_precision_between_stores=(profile == "T"))


def evaluate_reference_trajectory(
    inputs: ToleranceTrajectoryInputs,
) -> tuple[ToleranceTrajectoryApply, ...]:
    """Own the wide reference graph and reference optimizer at the same logical stores."""
    return _evaluate_trajectory(inputs, None, high_precision_between_stores=True)


def _evaluate_trajectory(
    inputs: ToleranceTrajectoryInputs,
    profile: ToleranceProfile | None,
    *,
    high_precision_between_stores: bool,
) -> tuple[ToleranceTrajectoryApply, ...]:
    _trajectory_scope(inputs)
    material = inputs.material
    optimizer = material.optimizer_configuration
    assert optimizer is not None  # The closed scope above establishes the optimizer owner.
    parameters = material.parameter_registry
    state = inputs.initialization.optimizer_state
    applies: list[ToleranceTrajectoryApply] = []
    for number, freeze in enumerate(inputs.freeze_selections, 1):
        starting_parameters, starting_state = parameters, state
        batch = f"scen001-{material.definition.roster_id}-{material.numeric_mode}-apply-{number}"
        graph = (
            evaluate_reference_baseline(
                material.configuration_record,
                parameters,
                material.input_tensor,
                material.target,
                batch,
            )
            if profile is None
            else evaluate_tolerance_variant(
                material.configuration_record,
                parameters,
                material.input_tensor,
                material.target,
                ToleranceEvaluationSelection(profile, batch),
            )
        )
        result = apply_step(
            graph_configuration=material.definition.graph_configuration,
            optimizer_configuration=optimizer,
            request=OptimizerStepRequest(
                parameter_registry=parameters,
                gradient_registry=graph.backward.gradient_registry,
                optimizer_state=state.state,
                freeze_selection=freeze,
                phase_context=material.phase_context,
            ),
            high_precision_between_stores=high_precision_between_stores,
        )
        parameters = result.parameter_registry
        state = _encoded_state(material, result.optimizer_state, state.ledger, state.ledger_payload)
        applies.append(
            ToleranceTrajectoryApply(
                number,
                graph,
                parameters,
                state,
                starting_parameters,
                starting_state,
                freeze,
            )
        )
        if number == _FREEZE_APPLY_NUMBER and inputs.reset_provider is not None:
            reset, state = _reset_trajectory(inputs, (parameters, state))
            parameters = reset.parameter_registry
            applies[-1] = replace(applies[-1], reset=(reset, state))
    return tuple(applies)
