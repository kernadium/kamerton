"""Materialize the exact SCEN-001 inputs and graph evidence without persistence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast, final

import numpy as np

from ...configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    OptimizerConfiguration,
    configuration_sha256,
    serialize_configuration,
)
from ...data_type import FloatTensor, NumericMode, Target
from ...engine import initialize_parameters, validate_parameters
from ...engine.inference import CachedForwardRequest, ForwardNumericRequest, forward
from ...engine.training import BackwardRequest, backward
from ...errors import CanonicalReferenceError
from ...optimizer.update.transaction_generation import OptimizerPhaseContext
from ...tensorpack import TensorDType, TensorRecord, encode_tensorpack
from ..artifacts.activation_cache_artifacts import activation_cache_records
from ..artifacts.artifact_records import gradient_records, parameter_records
from ..artifacts.fixture_artifacts import materialize_mode_fixture
from ..artifacts.phase_artifacts import (
    ScenVariantId,
    scen_backward_comparison_sites,
    scen_forward_comparison_sites,
)
from ..optimizer_composition.optimizer_composition import optimizer_phase_context
from ..scenarios.adversarial_fixture import (
    CertifiedAdversarialFixture,
    build_certified_adversarial_fixture,
)
from ..scenarios.scenario_execution import (
    GraphPhaseExecution,
    ScenarioGraphRequest,
    execute_graph_phase,
    scen_optimizer_configuration,
)
from ..scenarios.scenario_generation import (
    ScenarioDefinition,
    materialize_scenario_fixture,
    scenario_definition,
)

_GOLDENLESS_ROSTER: Final = "4"


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CaseInputMaterial:
    """Carry shared logical inputs and separately rounded effective operands."""

    definition: ScenarioDefinition
    numeric_mode: NumericMode
    configuration_record: ConfigurationRecord
    configuration_payload: bytes
    configuration_byte_count: int
    configuration_digest: str
    optimizer_configuration: OptimizerConfiguration | None
    input_tensor: FloatTensor
    target: Target
    parameter_registry: Mapping[str, FloatTensor]
    logical_input_payload: bytes
    logical_target_payload: bytes
    effective_input_payload: bytes
    effective_target_payload: bytes
    initial_parameters_payload: bytes
    adversarial_fixture: CertifiedAdversarialFixture | None

    @property
    def phase_context(self) -> OptimizerPhaseContext:
        """Bind the original logical artifacts retained before mode-specific materialization."""

        return optimizer_phase_context(
            self.configuration_digest, self.logical_input_payload, self.logical_target_payload
        )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GraphEvidenceMaterial:
    """Carry one executed phase and its retained TensorPack evidence."""

    execution: GraphPhaseExecution | None
    activation_cache_payload: bytes
    forward_output_payload: bytes
    forward_pre_round_payload: bytes | None
    backward_output_payload: bytes
    backward_pre_round_payload: bytes | None
    gradient_snapshot_payload: bytes
    comparison_sites: tuple[str, ...]
    observed_only: bool


def _execution_configuration(
    definition: ScenarioDefinition, mode: NumericMode
) -> ConfigurationRecord:
    optimizer = (
        None
        if definition.optimizer_variant is None
        else scen_optimizer_configuration(definition.optimizer_variant)
    )
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=definition.graph_configuration,
        workload_configuration=definition.workload_configuration,
        optimizer_configuration=optimizer,
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id=f"scen001_{definition.variant_id}_{mode}",
            target_id="none",
            device_id="none",
            master_dtype="fp32",
            compute_dtype=mode,
            accumulation_dtype="fp64",
            storage_dtype=mode,
            materialization_permission="none",
        ),
    )


def _logical_payloads(
    definition: ScenarioDefinition, input_tensor: FloatTensor, target: Target
) -> tuple[bytes, bytes]:
    logical = materialize_mode_fixture(
        definition.graph_configuration,
        definition.workload_configuration,
        input_tensor,
        target,
        "fp32",
    )
    return encode_tensorpack((logical.input_record,)), encode_tensorpack((logical.target_record,))


def _ordinary_inputs(
    definition: ScenarioDefinition,
    shared_parameters: Mapping[str, FloatTensor] | None,
) -> tuple[FloatTensor, Target, Mapping[str, FloatTensor]]:
    fixture = materialize_scenario_fixture(definition.roster_id)
    parameters = (
        initialize_parameters(definition.graph_configuration, definition.initialization_input)
        if shared_parameters is None
        else validate_parameters(definition.graph_configuration, shared_parameters)
    )
    return (
        fixture.input_data,
        fixture.target,
        parameters,
    )


def materialize_case_inputs(
    roster_id: str,
    numeric_mode: NumericMode,
    *,
    shared_parameters: Mapping[str, FloatTensor] | None = None,
) -> CaseInputMaterial:
    """Materialize one paired row, consuming hostile bytes directly when required."""

    definition = scenario_definition(roster_id)
    record = _execution_configuration(definition, numeric_mode)
    configuration_payload = serialize_configuration(record)
    configuration_digest = configuration_sha256(configuration_payload)
    if roster_id == "1-adv":
        if shared_parameters is not None:
            raise CanonicalReferenceError(
                "hostile parameters cannot be replaced by a shared registry"
            )
        adversarial = build_certified_adversarial_fixture(
            configuration_sha256=configuration_digest,
        )
        logical_input = adversarial.input_data
        logical_target: Target = adversarial.target
        parameters = adversarial.parameters
    else:
        adversarial = None
        logical_input, logical_target, parameters = _ordinary_inputs(definition, shared_parameters)
    effective = materialize_mode_fixture(
        definition.graph_configuration,
        definition.workload_configuration,
        logical_input,
        logical_target,
        numeric_mode,
    )
    logical_input_payload, logical_target_payload = _logical_payloads(
        definition, logical_input, logical_target
    )
    return CaseInputMaterial(
        definition=definition,
        numeric_mode=numeric_mode,
        configuration_record=record,
        configuration_payload=configuration_payload,
        configuration_byte_count=len(configuration_payload),
        configuration_digest=configuration_digest,
        optimizer_configuration=record.optimizer_configuration,
        input_tensor=effective.input_tensor,
        target=effective.target,
        parameter_registry=parameters,
        logical_input_payload=logical_input_payload,
        logical_target_payload=logical_target_payload,
        effective_input_payload=encode_tensorpack((effective.input_record,)),
        effective_target_payload=encode_tensorpack((effective.target_record,)),
        initial_parameters_payload=encode_tensorpack(
            parameter_records(definition.graph_configuration, parameters)
        ),
        adversarial_fixture=adversarial,
    )


def _bf16_record(name: str, value: FloatTensor) -> TensorRecord:
    payload = value.astype("<f4", copy=False).tobytes(order="C")
    bits = np.frombuffer(payload, dtype="<u4")
    if bool((bits & np.uint32(0xFFFF)).any()):
        raise CanonicalReferenceError(f"goldenless observed site {name} is not a bf16 store")
    return TensorRecord(
        name=name,
        dtype=TensorDType.BF16,
        shape=value.shape,
        payload=(bits >> np.uint32(16)).astype("<u2").tobytes(order="C"),
    )


def _fp32_record(name: str, value: FloatTensor) -> TensorRecord:
    if value.dtype != np.dtype(np.float32) or not bool(np.isfinite(value).all()):
        raise CanonicalReferenceError(f"observed site {name} must contain finite fp32 values")
    return TensorRecord(
        name=name,
        dtype=TensorDType.FP32,
        shape=value.shape,
        payload=value.astype("<f4", copy=False).tobytes(order="C"),
    )


def _goldenless_evidence(
    material: CaseInputMaterial, parameter_registry: Mapping[str, FloatTensor], batch_identity: str
) -> GraphEvidenceMaterial:
    configuration = material.definition.graph_configuration
    result = forward(
        configuration,
        material.definition.workload_configuration,
        parameter_registry,
        material.input_tensor,
        CachedForwardRequest(
            batch_identity,
            material.configuration_digest,
            ForwardNumericRequest("bf16", True),
        ),
    )
    backward_result = backward(
        configuration,
        material.definition.workload_configuration,
        parameter_registry,
        result,
        BackwardRequest(material.target, material.configuration_digest),
    )
    forward_records = (
        _bf16_record(
            "blocks.00000000.next_residual_stream",
            result.activation_record.blocks[0].next_residual_stream,
        ),
        _bf16_record("logits", result.output),
    )
    backward_records = (
        _fp32_record("loss", cast(FloatTensor, np.asarray(backward_result.loss, dtype=np.float32))),
        _bf16_record("input_gradient", backward_result.input_gradient),
        *gradient_records(configuration, backward_result.gradient_registry.entries),
    )
    sites = tuple(
        sorted(
            (record.name for record in (*forward_records, *backward_records)),
            key=lambda value: value.encode("utf-8"),
        )
    )
    return GraphEvidenceMaterial(
        execution=None,
        activation_cache_payload=encode_tensorpack(
            activation_cache_records(
                configuration,
                material.definition.workload_configuration,
                result.activation_record,
            )
        ),
        forward_output_payload=encode_tensorpack(forward_records),
        forward_pre_round_payload=None,
        backward_output_payload=encode_tensorpack(backward_records),
        backward_pre_round_payload=None,
        gradient_snapshot_payload=encode_tensorpack(
            gradient_records(configuration, backward_result.gradient_registry.entries)
        ),
        comparison_sites=sites,
        observed_only=True,
    )


def execute_case_graph(
    material: CaseInputMaterial,
    *,
    parameter_registry: Mapping[str, FloatTensor] | None = None,
    apply_number: int = 1,
) -> GraphEvidenceMaterial:
    """Execute one graph phase, keeping roster 4 strictly observed rather than expected."""

    parameters = material.parameter_registry if parameter_registry is None else parameter_registry
    batch_identity = (
        f"scen001-{material.definition.roster_id}-{material.numeric_mode}-apply-{apply_number}"
    )
    if material.definition.roster_id == _GOLDENLESS_ROSTER:
        return _goldenless_evidence(material, parameters, batch_identity)
    configuration = material.definition.graph_configuration
    execution = execute_graph_phase(
        ScenarioGraphRequest(
            graph_configuration=configuration,
            workload_configuration=material.definition.workload_configuration,
            variant_id=cast(ScenVariantId, material.definition.variant_id),
            parameter_registry=parameters,
            input_tensor=material.input_tensor,
            target=material.target,
            numeric_mode=material.numeric_mode,
            batch_identity=batch_identity,
            configuration_sha256=material.configuration_digest,
        )
    )
    forward_sites = scen_forward_comparison_sites(
        configuration,
        material.definition.workload_configuration,
        cast(ScenVariantId, material.definition.variant_id),
    )
    backward_sites = scen_backward_comparison_sites(
        configuration,
        material.definition.workload_configuration,
        cast(ScenVariantId, material.definition.variant_id),
    )
    return GraphEvidenceMaterial(
        execution=execution,
        activation_cache_payload=encode_tensorpack(
            activation_cache_records(
                configuration,
                material.definition.workload_configuration,
                execution.forward_result.activation_record,
            )
        ),
        forward_output_payload=encode_tensorpack(execution.forward_records.stored),
        forward_pre_round_payload=encode_tensorpack(execution.forward_records.pre_round_companions),
        backward_output_payload=encode_tensorpack(execution.backward_records.stored),
        backward_pre_round_payload=encode_tensorpack(
            execution.backward_records.pre_round_companions
        ),
        gradient_snapshot_payload=encode_tensorpack(
            gradient_records(configuration, execution.backward_result.gradient_registry.entries)
        ),
        comparison_sites=tuple(
            sorted({*forward_sites, *backward_sites}, key=lambda value: value.encode("utf-8"))
        ),
        observed_only=False,
    )


__all__ = [
    "CaseInputMaterial",
    "GraphEvidenceMaterial",
    "execute_case_graph",
    "materialize_case_inputs",
]
