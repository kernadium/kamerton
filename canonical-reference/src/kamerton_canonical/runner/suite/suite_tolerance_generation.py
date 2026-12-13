"""Generate and encode the complete typed TOL-001 assets for one suite case."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from ...configuration import plan_parameter_shapes
from ...data_type import Float64Tensor, FloatTensor
from ...diagnostics.elementary_envelope_codec import (
    decode_elementary_envelope_catalog,
    elementary_envelope_catalog_sha256,
)
from ...diagnostics.tolerance_asset_codec import decode_tolerance_asset, encode_tolerance_asset
from ...diagnostics.tolerance_asset_records import GraphPhaseToleranceAsset
from ...engine import block_prefix
from ...errors import CanonicalReferenceError
from ...optimizer.cohorts import intermediate_update_cohort_ordinal
from ...optimizer.tolerance.tolerance import OptimizerToleranceInputs
from ...optimizer.tolerance.tolerance_arithmetic import immutable_floor
from ...optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
    encode_optimizer_tolerance_asset,
)
from ...optimizer.tolerance.tolerance_types import (
    OptimizerApplyToleranceAsset,
    OptimizerTensorTolerance,
)
from ...optimizer.update.core import OptimizerStepRequest
from ..optimizer_composition.optimizer_composition import (
    derive_optimizer_apply_tolerance_asset,
    zero_optimizer_tolerance_inputs,
)
from ..protocol.protocol_records import decode_freeze_selection_json
from ..tolerance_evidence.tolerance_asset import derive_graph_phase_tolerance_asset
from .suite_artifact_writer import EncodedToleranceArtifact
from .suite_case_material import CaseInputMaterial, GraphEvidenceMaterial
from .suite_training_generation import TrainingApplyMaterial, TrainingCaseMaterial

_POST_NEURON_RESET_APPLY = 3


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _input_sha256(*payloads: bytes) -> tuple[str, ...]:
    return tuple(
        sorted(
            {_sha256(payload) for payload in payloads},
            key=lambda value: value.encode(),
        )
    )


def _authenticated_catalog_sha256(payload: bytes) -> str:
    digest = elementary_envelope_catalog_sha256(payload)
    decode_elementary_envelope_catalog(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=digest,
    )
    return digest


def _checked_graph_payload(asset: GraphPhaseToleranceAsset) -> bytes:
    payload = encode_tolerance_asset(asset)
    decode_tolerance_asset(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=_sha256(payload),
    )
    return payload


def _checked_optimizer_payload(asset: OptimizerApplyToleranceAsset) -> bytes:
    payload = encode_optimizer_tolerance_asset(asset)
    decode_optimizer_tolerance_asset(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=_sha256(payload),
    )
    return payload


def _graph_tolerances(
    material: CaseInputMaterial,
    evidence: GraphEvidenceMaterial,
    prefix: str,
    starting_parameters_payload: bytes,
    catalog_payload: bytes,
) -> tuple[EncodedToleranceArtifact, EncodedToleranceArtifact]:
    execution = evidence.execution
    if execution is None:
        raise CanonicalReferenceError("goldenless evidence cannot produce a TOL-001 asset")
    forward_trace = execution.forward_result.numeric_trace
    backward_trace = execution.backward_result.numeric_trace
    if forward_trace is None or backward_trace is None:
        raise CanonicalReferenceError("golden-bearing execution omitted its numeric trace")
    configuration = material.definition.graph_configuration
    workload_configuration = material.definition.workload_configuration
    forward_asset = derive_graph_phase_tolerance_asset(
        configuration,
        workload_configuration,
        "canonical_forward_v1",
        material.numeric_mode,
        forward_trace,
    )
    backward_asset = derive_graph_phase_tolerance_asset(
        configuration,
        workload_configuration,
        "canonical_backward_v1",
        material.numeric_mode,
        backward_trace,
    )
    forward_payload = _checked_graph_payload(forward_asset)
    backward_payload = _checked_graph_payload(backward_asset)
    forward_inputs = [
        catalog_payload,
        material.configuration_payload,
        material.effective_input_payload,
        starting_parameters_payload,
        evidence.activation_cache_payload,
        evidence.forward_output_payload,
    ]
    if evidence.forward_pre_round_payload is not None:
        forward_inputs.append(evidence.forward_pre_round_payload)
    backward_inputs = [
        catalog_payload,
        material.configuration_payload,
        material.effective_target_payload,
        starting_parameters_payload,
        evidence.activation_cache_payload,
        evidence.backward_output_payload,
        evidence.gradient_snapshot_payload,
        forward_payload,
    ]
    if evidence.backward_pre_round_payload is not None:
        backward_inputs.append(evidence.backward_pre_round_payload)
    return (
        EncodedToleranceArtifact(
            role=f"{prefix}_forward_tolerance",
            payload=forward_payload,
            input_sha256=_input_sha256(*forward_inputs),
        ),
        EncodedToleranceArtifact(
            role=f"{prefix}_backward_tolerance",
            payload=backward_payload,
            input_sha256=_input_sha256(*backward_inputs),
        ),
    )


def _row_mapping(
    rows: tuple[OptimizerTensorTolerance, ...], suffix: str
) -> Mapping[str, Float64Tensor]:
    mapped: dict[str, Float64Tensor] = {}
    for value in rows:
        comparison_id = value.comparison_id
        if type(comparison_id) is not str or not comparison_id.endswith(suffix):
            raise CanonicalReferenceError("optimizer comparison ID has the wrong suffix")
        mapped[comparison_id.removesuffix(suffix)] = value.per_coordinate_absolute_limits
    return MappingProxyType(mapped)


def _next_optimizer_inputs(
    asset: OptimizerApplyToleranceAsset,
    exact_gradient: Mapping[str, Float64Tensor],
) -> OptimizerToleranceInputs:
    return OptimizerToleranceInputs(
        master_parameter=_row_mapping(asset.master_parameters, ".master_parameter"),
        gradient=exact_gradient,
        first_moment=_row_mapping(asset.first_moments, ".first_moment"),
        second_moment=_row_mapping(asset.second_moments, ".second_moment"),
        first_beta_product=asset.first_beta_product.per_coordinate_absolute_limits,
        second_beta_product=asset.second_beta_product.per_coordinate_absolute_limits,
    )


def _reset_slice(tensor: Float64Tensor, axis: int, index: int) -> Float64Tensor:
    reset = np.array(tensor, dtype=np.float64, copy=True)
    if axis == 0:
        reset[index, :] = 0.0
    else:
        reset[:, index] = 0.0
    return immutable_floor(reset)


def _after_neuron_reset(
    material: CaseInputMaterial,
    training: TrainingCaseMaterial,
    inputs: OptimizerToleranceInputs,
) -> OptimizerToleranceInputs:
    neuron_reset = training.neuron_reset
    if neuron_reset is None:
        raise CanonicalReferenceError("four-apply tolerance chain omitted neuron reset")
    master = dict(inputs.master_parameter)
    first = dict(inputs.first_moment)
    second = dict(inputs.second_moment)
    first_product = np.array(inputs.first_beta_product, dtype=np.float64, copy=True)
    second_product = np.array(inputs.second_beta_product, dtype=np.float64, copy=True)
    graph = material.definition.graph_configuration
    for selected in neuron_reset.result.event.selected_slices:
        prefix = block_prefix(selected.block_number)
        reset_roles = (
            (f"{prefix}.up_projection.weight", 0),
            (f"{prefix}.gate_projection.weight", 0),
            (f"{prefix}.down_projection.weight", 1),
        )
        for name, axis in reset_roles:
            master[name] = _reset_slice(master[name], axis, selected.intermediate_index)
            first[name] = _reset_slice(first[name], axis, selected.intermediate_index)
            second[name] = _reset_slice(second[name], axis, selected.intermediate_index)
        ordinal = intermediate_update_cohort_ordinal(
            plan_parameter_shapes(graph), selected.block_number, selected.intermediate_index
        )
        first_product[ordinal] = 0.0
        second_product[ordinal] = 0.0
    return OptimizerToleranceInputs(
        master_parameter=MappingProxyType(master),
        gradient=inputs.gradient,
        first_moment=MappingProxyType(first),
        second_moment=MappingProxyType(second),
        first_beta_product=immutable_floor(first_product),
        second_beta_product=immutable_floor(second_product),
    )


def _apply_request(
    material: CaseInputMaterial,
    apply: TrainingApplyMaterial,
    parameters: Mapping[str, FloatTensor],
) -> OptimizerStepRequest:
    """Join the retained gradient, original phase context and authenticated freeze selection."""

    freeze_sha256 = _sha256(apply.freeze_selection_payload)
    freeze = decode_freeze_selection_json(
        material.definition.graph_configuration,
        apply.freeze_selection_payload,
        expected_byte_count=len(apply.freeze_selection_payload),
        expected_sha256=freeze_sha256,
    )
    graph_execution = apply.graph_evidence.execution
    if graph_execution is None:
        raise CanonicalReferenceError("optimizer tolerance needs golden graph execution")
    return OptimizerStepRequest(
        parameter_registry=parameters,
        gradient_registry=graph_execution.backward_result.gradient_registry,
        optimizer_state=apply.starting_optimizer_state.state,
        freeze_selection=freeze,
        phase_context=material.phase_context,
    )


def _optimizer_inputs(
    material: CaseInputMaterial,
    training: TrainingCaseMaterial,
    catalog_payload: bytes,
) -> tuple[EncodedToleranceArtifact, ...]:
    optimizer = material.optimizer_configuration
    if optimizer is None:
        raise CanonicalReferenceError("training tolerance generation requires an optimizer")
    graph = material.definition.graph_configuration
    exact_zero = zero_optimizer_tolerance_inputs(graph)
    inputs = exact_zero
    parameters = material.parameter_registry
    artifacts: list[EncodedToleranceArtifact] = []
    previous_optimizer_payload: bytes | None = None
    for apply in training.applies:
        if apply.apply_number == _POST_NEURON_RESET_APPLY:
            inputs = _after_neuron_reset(material, training, inputs)
            if training.neuron_reset is None:
                raise CanonicalReferenceError("apply3 cannot start without neuron reset")
            parameters = training.neuron_reset.result.parameter_registry
        graph_assets = _graph_tolerances(
            material,
            apply.graph_evidence,
            f"apply{apply.apply_number:02d}",
            apply.starting_parameters_payload,
            catalog_payload,
        )
        artifacts.extend(graph_assets)
        request = _apply_request(material, apply, parameters)
        optimizer_asset = derive_optimizer_apply_tolerance_asset(
            graph,
            optimizer,
            request,
            OptimizerToleranceInputs(
                master_parameter=inputs.master_parameter,
                gradient=exact_zero.gradient,
                first_moment=inputs.first_moment,
                second_moment=inputs.second_moment,
                first_beta_product=inputs.first_beta_product,
                second_beta_product=inputs.second_beta_product,
            ),
        )
        optimizer_payload = _checked_optimizer_payload(optimizer_asset)
        optimizer_source_payloads = [
            catalog_payload,
            material.configuration_payload,
            apply.starting_parameters_payload,
            apply.starting_optimizer_state.descriptor_payload,
            apply.graph_evidence.gradient_snapshot_payload,
            apply.freeze_selection_payload,
            graph_assets[1].payload,
        ]
        if previous_optimizer_payload is not None:
            optimizer_source_payloads.append(previous_optimizer_payload)
        artifacts.append(
            EncodedToleranceArtifact(
                role=f"apply{apply.apply_number:02d}_optimizer_tolerance",
                payload=optimizer_payload,
                input_sha256=_input_sha256(*optimizer_source_payloads),
            )
        )
        inputs = _next_optimizer_inputs(optimizer_asset, exact_zero.gradient)
        parameters = apply.result.parameter_registry
        previous_optimizer_payload = optimizer_payload
    return tuple(artifacts)


def generate_case_tolerances(
    material: CaseInputMaterial,
    graph: GraphEvidenceMaterial | None,
    training: TrainingCaseMaterial | None,
    *,
    elementary_envelope_catalog_payload: bytes,
) -> tuple[EncodedToleranceArtifact, ...]:
    """Generate every typed tolerance asset, or the exact empty case-4 set."""

    _authenticated_catalog_sha256(elementary_envelope_catalog_payload)
    if material.definition.roster_id == "4":
        if graph is None or not graph.observed_only or training is not None:
            raise CanonicalReferenceError("goldenless diagnostic has the wrong execution shape")
        return ()
    if training is not None:
        if graph is not None:
            raise CanonicalReferenceError(
                "training tolerances must consume per-apply graph evidence"
            )
        return _optimizer_inputs(material, training, elementary_envelope_catalog_payload)
    if graph is None:
        raise CanonicalReferenceError("golden-bearing graph case omitted its graph evidence")
    return _graph_tolerances(
        material,
        graph,
        "phase01",
        material.initial_parameters_payload,
        elementary_envelope_catalog_payload,
    )


__all__ = ["generate_case_tolerances"]
