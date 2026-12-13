"""In-memory SCEN-001 graph and optimizer composition execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast, final

from ...configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    WorkloadConfiguration,
)
from ...data_type import FloatTensor, NumericMode, Target
from ...engine.inference import CachedForwardRequest, ForwardNumericRequest, ForwardResult, forward
from ...engine.training import BackwardRequest, BackwardResult, backward
from ...errors import CanonicalReferenceError
from ...optimizer.cohorts import FreezeSelection
from ...optimizer.update.core import OptimizerState, OptimizerStepRequest, OptimizerStepResult
from ...optimizer.update.transaction_generation import OptimizerPhaseContext
from ...tensorpack import encode_tensorpack
from ..artifacts.activation_cache_artifacts import activation_cache_records
from ..artifacts.artifact_records import optimizer_state_records, parameter_records
from ..artifacts.phase_artifacts import (
    PhaseTensorRecords,
    ScenVariantId,
    backward_phase_records,
    forward_phase_records,
    scen_backward_comparison_sites,
    scen_forward_comparison_sites,
)
from ..optimizer_composition.optimizer_composition import apply_step


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GraphPhaseExecution:
    """Retain one forward/backward evaluation and its selected output records."""

    forward_result: ForwardResult
    backward_result: BackwardResult
    forward_records: PhaseTensorRecords
    backward_records: PhaseTensorRecords


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingStepExecution:
    """Retain one graph evaluation followed by one explicit optimizer transaction."""

    graph_phase: GraphPhaseExecution
    optimizer_step: OptimizerStepResult


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingStepFingerprint:
    """Carry exact bytes for every phase-composition comparison output."""

    optimizer_variant: str
    parameter_generation_id: str
    tensorpacks: tuple[bytes, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioGraphRequest:
    """Carry every explicit input to one phase-isolated graph evaluation."""

    graph_configuration: ModelConfiguration
    workload_configuration: WorkloadConfiguration
    variant_id: ScenVariantId
    parameter_registry: Mapping[str, FloatTensor]
    input_tensor: FloatTensor
    target: Target
    numeric_mode: NumericMode
    batch_identity: str
    configuration_sha256: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioTrainingRequest:
    """Extend one graph request with exact optimizer state and freeze selection."""

    graph_request: ScenarioGraphRequest
    optimizer_configuration: OptimizerConfiguration
    optimizer_state: OptimizerState
    freeze_selection: FreezeSelection
    phase_context: OptimizerPhaseContext


def scen_optimizer_configuration(optimizer_variant: str) -> OptimizerConfiguration:
    """Materialize the one SCEN-001 optimizer recipe for either admitted storage variant."""

    if optimizer_variant not in ("adamw32", "hybrid_blockwise_adamw8bit"):
        raise CanonicalReferenceError("optimizer_variant is outside the SCEN-001 recipe")
    return OptimizerConfiguration(
        optimizer_variant=cast(OptimizerVariant, optimizer_variant),
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def execute_graph_phase(request: ScenarioGraphRequest) -> GraphPhaseExecution:
    """Execute one traced forward/backward pair and materialize its exact selected records."""

    if type(request) is not ScenarioGraphRequest:
        raise CanonicalReferenceError("request must be an exact ScenarioGraphRequest")
    configuration = request.graph_configuration
    forward_result = forward(
        configuration,
        request.workload_configuration,
        request.parameter_registry,
        request.input_tensor,
        CachedForwardRequest(
            request.batch_identity,
            request.configuration_sha256,
            ForwardNumericRequest(request.numeric_mode, True),
        ),
    )
    backward_result = backward(
        configuration,
        request.workload_configuration,
        request.parameter_registry,
        forward_result,
        BackwardRequest(request.target, request.configuration_sha256),
    )
    forward_records = forward_phase_records(
        configuration,
        request.workload_configuration,
        forward_result,
        variant_id=request.variant_id,
        comparison_sites=scen_forward_comparison_sites(
            configuration, request.workload_configuration, request.variant_id
        ),
    )
    backward_records = backward_phase_records(
        configuration,
        request.workload_configuration,
        backward_result,
        variant_id=request.variant_id,
        comparison_sites=scen_backward_comparison_sites(
            configuration, request.workload_configuration, request.variant_id
        ),
    )
    return GraphPhaseExecution(
        forward_result=forward_result,
        backward_result=backward_result,
        forward_records=forward_records,
        backward_records=backward_records,
    )


def execute_training_step(request: ScenarioTrainingRequest) -> TrainingStepExecution:
    """Compose the three isolated phases from one explicit immutable starting request."""

    if type(request) is not ScenarioTrainingRequest:
        raise CanonicalReferenceError("request must be an exact ScenarioTrainingRequest")
    graph_request = request.graph_request
    if type(graph_request) is not ScenarioGraphRequest:
        raise CanonicalReferenceError("graph_request must be an exact ScenarioGraphRequest")
    if type(request.phase_context) is not OptimizerPhaseContext:
        raise CanonicalReferenceError("graph training requires a graph-backed phase context")
    if request.phase_context.configuration_sha256 != graph_request.configuration_sha256:
        raise CanonicalReferenceError("training phase context configuration mismatch")
    graph_phase = execute_graph_phase(graph_request)
    optimizer_step = apply_step(
        graph_configuration=graph_request.graph_configuration,
        optimizer_configuration=request.optimizer_configuration,
        request=OptimizerStepRequest(
            parameter_registry=graph_request.parameter_registry,
            gradient_registry=graph_phase.backward_result.gradient_registry,
            optimizer_state=request.optimizer_state,
            freeze_selection=request.freeze_selection,
            phase_context=request.phase_context,
        ),
    )
    return TrainingStepExecution(graph_phase=graph_phase, optimizer_step=optimizer_step)


def training_step_fingerprint(
    graph_configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    execution: TrainingStepExecution,
) -> TrainingStepFingerprint:
    """Serialize every composition output needed for an exact independent comparison."""

    if type(graph_configuration) is not ModelConfiguration:
        raise CanonicalReferenceError("graph_configuration must be an exact ModelConfiguration")
    if type(execution) is not TrainingStepExecution:
        raise CanonicalReferenceError("execution must be an exact TrainingStepExecution")
    graph = execution.graph_phase
    step = execution.optimizer_step
    if type(graph) is not GraphPhaseExecution or type(step) is not OptimizerStepResult:
        raise CanonicalReferenceError("training step contains the wrong exact result types")
    state = step.optimizer_state
    return TrainingStepFingerprint(
        optimizer_variant=state.optimizer_variant,
        parameter_generation_id=state.parameter_generation_id,
        tensorpacks=(
            encode_tensorpack(
                activation_cache_records(
                    graph_configuration,
                    workload_configuration,
                    graph.forward_result.activation_record,
                )
            ),
            encode_tensorpack(graph.forward_records.stored),
            encode_tensorpack(graph.forward_records.pre_round_companions),
            encode_tensorpack(graph.backward_records.stored),
            encode_tensorpack(graph.backward_records.pre_round_companions),
            encode_tensorpack(parameter_records(graph_configuration, step.parameter_registry)),
            encode_tensorpack(optimizer_state_records(graph_configuration, state)),
        ),
    )


def verify_phase_composition(
    isolated: TrainingStepFingerprint, composed: TrainingStepFingerprint
) -> None:
    """Require phase-isolated and whole-step executions to agree in every exact output byte."""

    if (
        type(isolated) is not TrainingStepFingerprint
        or type(composed) is not TrainingStepFingerprint
    ):
        raise CanonicalReferenceError("composition inputs must be exact fingerprints")
    if isolated != composed:
        raise CanonicalReferenceError(
            "phase-isolated execution differs from train-step composition"
        )
