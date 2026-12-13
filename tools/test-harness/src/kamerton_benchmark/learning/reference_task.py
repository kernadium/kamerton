"""Compute canonical CPU reference initial state and held-out Fashion-MNIST threshold."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    configuration_sha256,
    decode_initialization_input,
    initialization_input_bytes,
    initialization_input_sha256,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_canonical.configuration.optimizer import OptimizerConfiguration
from kamerton_canonical.data_type import FloatTensor, Target
from kamerton_canonical.engine import (
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    evaluate_forward,
    initialize_parameters,
    parameter_fingerprint,
)
from kamerton_canonical.engine.registry import ParameterRegistry, parameter_generation_id
from kamerton_canonical.kernels import loss_value
from kamerton_canonical.optimizer.cohorts import FreezeSelection
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import OptimizerStateAndLedger
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_records
from kamerton_canonical.optimizer.update.core import OptimizerState, create_state
from kamerton_canonical.random_number_generation import philox4x32_10
from kamerton_canonical.runner.artifacts.artifact_records import parameter_records
from kamerton_canonical.runner.artifacts.phase_artifacts import ScenVariantId
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    canonical_optimizer_parameter_registry_port,
    dump_optimizer_state,
    optimizer_phase_context,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    TENSORPACK_CONTRACT_ID,
    TENSORPACK_MEDIA_TYPE,
    OrdinaryArtifactReference,
    encode_initialization_record,
    initialization_record,
    initialization_record_sha256,
)
from kamerton_canonical.runner.scenarios.scenario_execution import (
    ScenarioGraphRequest,
    ScenarioTrainingRequest,
    execute_training_step,
)
from kamerton_canonical.tensorpack import encode_tensor_records
from kamerton_canonical.tensorpack.records import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
)
from numpy.typing import NDArray

from ..jsonio import MAXIMUM_JSON_BYTES, BenchmarkError, sha256_bytes
from .settings import LearningTaskSettings, canonical_execution, optimizer_configuration

_TENSORPACK_BUDGET = TensorPackResourceBudget(
    maximum_file_byte_count=MAXIMUM_JSON_BYTES,
    maximum_tensor_count=100,
    maximum_total_payload_byte_count=MAXIMUM_JSON_BYTES,
)
_SCENARIO_VARIANTS: dict[str, ScenVariantId] = {
    "adamw32": "adamw32_cross_entropy_output_bias",
    "hybrid_blockwise_adamw8bit": "hybrid_cross_entropy_output_bias",
}
TRAIN_ROW_STREAM_ID = 0x5000_0000_0000_0007
HELDOUT_ROW_STREAM_ID = 0x5000_0000_0000_0008
_WORD_MASK = 0xFFFF_FFFF
_U32_SPACE = 1 << 32
_U64_LIMIT = 1 << 64
_MAX_POOL_ROWS = 1 << 31


@dataclass(frozen=True, slots=True)
class ReferenceContext:
    """Immutable canonical reference parameters and initial state before training."""

    settings: LearningTaskSettings
    optimizer_variant: str
    initial_payloads: dict[str, bytes]
    initial_registry: ParameterRegistry
    initial_state: OptimizerState


@dataclass(frozen=True, slots=True)
class SplitBatches:
    """Contiguous Fashion-MNIST slices ready for TensorPack and reference evaluation."""

    train_images: NDArray[np.float32]
    train_labels: NDArray[np.uint32]
    heldout_images: NDArray[np.float32]
    heldout_labels: NDArray[np.uint32]
    digest_sha256: str


def encode_tensor(
    name: str, dtype: TensorDType, values: NDArray[np.float32] | NDArray[np.uint32]
) -> bytes:
    """Encode one contiguous array into canonical TensorPack v1 bytes."""
    contiguous = np.ascontiguousarray(values)
    record = TensorRecord(
        name=name, dtype=dtype, shape=contiguous.shape, payload=contiguous.tobytes()
    )
    return encode_tensor_records((record,), _TENSORPACK_BUDGET)


def _tensorpack_artifact_reference(name: str, payload: bytes) -> OrdinaryArtifactReference:
    return OrdinaryArtifactReference(
        name=name,
        contract_id=TENSORPACK_CONTRACT_ID,
        media_type=TENSORPACK_MEDIA_TYPE,
        path=f"outputs/{name}",
        byte_count=str(len(payload)),
        sha256=sha256_bytes(payload),
    )


def encode_initial_state_payloads(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    execution: ExecutionConfiguration,
    parameter_seed: int,
) -> tuple[dict[str, bytes], ParameterRegistry, OptimizerState, bytes]:
    """Build and serialize canonical initial parameters, optimizer state, and init record."""
    parameter_plan = plan_parameter_shapes(model)
    seed_bytes = initialization_input_bytes(parameter_seed)
    authenticated_seed = decode_initialization_input(
        seed_bytes,
        expected_byte_count=len(seed_bytes),
        expected_sha256=initialization_input_sha256(seed_bytes),
    )
    raw_parameters = initialize_parameters(model, authenticated_seed)
    fingerprint = parameter_fingerprint(raw_parameters)
    registry = ParameterRegistry(
        entries=raw_parameters,
        parameter_generation_id=parameter_generation_id(
            raw_parameters, authenticated_fingerprint=fingerprint
        ),
        parameter_fingerprint_sha256=fingerprint,
    )
    state = create_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer,
        parameter_registry=registry,
        parameter_registry_port=canonical_optimizer_parameter_registry_port(),
    )
    initial_configuration = ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=model,
        workload_configuration=None,
        optimizer_configuration=optimizer,
        execution_configuration=execution,
    )
    configuration_bytes = serialize_configuration(initial_configuration)
    configuration_digest = configuration_sha256(configuration_bytes)
    parameters_payload = encode_tensor_records(
        parameter_records(model, raw_parameters), _TENSORPACK_BUDGET
    )
    state_tensorpack_payload = encode_tensor_records(
        optimizer_state_records(parameter_plan, state), _TENSORPACK_BUDGET
    )
    record_bytes = encode_initialization_record(
        initialization_record(
            configuration=initial_configuration,
            initialization_input=authenticated_seed,
            parameter_tensorpack=_tensorpack_artifact_reference(
                "initial_parameters", parameters_payload
            ),
            parameter_generation_id=state.parameter_generation_id,
            initial_state_tensorpack_or_null=_tensorpack_artifact_reference(
                "initial_optimizer_state_tensorpack", state_tensorpack_payload
            ),
        )
    )
    ledger = create_neuron_reset_generation_ledger_root(initialization_record_sha256(record_bytes))
    artifacts = dump_optimizer_state(
        configuration_payload=configuration_bytes,
        configuration_byte_count=len(configuration_bytes),
        configuration_digest=configuration_digest,
        parameter_registry=registry,
        candidate=OptimizerStateAndLedger(
            optimizer_state=state,
            neuron_reset_generation_ledger=ledger,
            source_configuration_sha256=configuration_digest,
        ),
    )
    payloads = {
        "initial_parameters": parameters_payload,
        "initial_optimizer_state_tensorpack": artifacts.state_tensorpack_bytes,
        "initialization_record": record_bytes,
        "initial_neuron_reset_ledger": artifacts.neuron_reset_generation_ledger_bytes,
        "initial_optimizer_state": artifacts.descriptor_bytes,
    }
    return payloads, registry, state, configuration_bytes


def create_reference_context(settings: LearningTaskSettings, variant: str) -> ReferenceContext:
    """Initialize canonical parameters and optimizer state matching engine init contracts."""
    payloads, registry, state, _configuration_bytes = encode_initial_state_payloads(
        settings.model_configuration,
        optimizer_configuration(settings, variant),
        canonical_execution(settings.reference_numeric_mode),
        int(settings.parameter_seed[2:], 16),
    )
    return ReferenceContext(
        settings=settings,
        optimizer_variant=variant,
        initial_payloads=payloads,
        initial_registry=registry,
        initial_state=state,
    )


def empirical_guess_loss(labels: NDArray[np.uint32], output_width: int) -> float:
    """Compute exact class-prior cross-entropy across the held-out labels."""
    counts = np.bincount(labels, minlength=output_width)
    probabilities = counts[counts > 0] / float(labels.shape[0])
    return float(-np.sum(probabilities * np.log(probabilities)))


def _prng_words(stream_id: int, seed: int) -> Iterator[int]:
    if not (0 <= stream_id < _U64_LIMIT and 0 <= seed < _U64_LIMIT):
        raise BenchmarkError("BENCH_LEARNING_DATASET", "PRNG-001 stream or seed exceeds u64")
    key_words = (seed & _WORD_MASK, (seed >> 32) & _WORD_MASK)
    stream_low = stream_id & _WORD_MASK
    stream_high = (stream_id >> 32) & _WORD_MASK
    block_counter = 0
    while True:
        counter_words = (
            block_counter & _WORD_MASK,
            (block_counter >> 32) & _WORD_MASK,
            stream_low,
            stream_high,
        )
        yield from philox4x32_10(counter_words, key_words)
        block_counter += 1


def select_nonrepeating_indices(
    total_rows: int,
    needed_rows: int,
    *,
    stream_id: int,
    seed: int,
) -> NDArray[np.intp]:
    """Select ordered distinct row indices via unbiased 32-bit PRNG-001 rejection."""
    if needed_rows <= 0 or total_rows < needed_rows or total_rows > _MAX_POOL_ROWS:
        raise BenchmarkError(
            "BENCH_LEARNING_DATASET", "row selection bounds exceed split size or PRNG-001 range"
        )
    words = _prng_words(stream_id, seed)
    pool = list(range(total_rows))
    for position in range(needed_rows):
        remaining = total_rows - position
        limit = _U32_SPACE - (_U32_SPACE % remaining)
        candidate = next(words)
        while candidate >= limit:
            candidate = next(words)
        swap_index = position + (candidate % remaining)
        pool[position], pool[swap_index] = pool[swap_index], pool[position]
    return np.asarray(pool[:needed_rows], dtype=np.intp)


def _evaluate_heldout_metrics(
    settings: LearningTaskSettings,
    execution: ExecutionConfiguration,
    parameters: Mapping[str, FloatTensor],
    batches: SplitBatches,
) -> tuple[float, float]:
    model = settings.model_configuration
    workload = settings.workload_configuration
    eval_configuration = ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=model,
        workload_configuration=workload,
        optimizer_configuration=None,
        execution_configuration=execution,
    )
    eval_digest = configuration_sha256(serialize_configuration(eval_configuration))
    batch_size = workload.batch_size
    losses: list[float] = []
    correct = 0
    total = 0
    for batch_index in range(settings.heldout_batch_count):
        start = batch_index * batch_size
        stop = start + batch_size
        evaluation = evaluate_forward(
            model,
            workload,
            parameters,
            batches.heldout_images[start:stop],
            ForwardEvaluationRequest(
                batch_identity=f"heldout_{batch_index:02d}",
                configuration_sha256=eval_digest,
                numeric_request=ForwardNumericRequest(numeric_mode=settings.reference_numeric_mode),
                retain_activation_cache=False,
            ),
        )
        batch_labels = batches.heldout_labels[start:stop]
        losses.append(
            float(
                loss_value(
                    model,
                    workload,
                    evaluation.output,
                    cast(Target, batch_labels),
                    settings.reference_numeric_mode,
                )
            )
        )
        predictions = np.argmax(np.asarray(evaluation.output, dtype=np.float32), axis=1)
        correct += int(np.sum(predictions == np.asarray(batch_labels, dtype=np.int64)))
        total += int(batch_labels.shape[0])
    return math.fsum(losses) / len(losses), float(correct) / float(total)


def compute_canonical_reference_metrics(
    context: ReferenceContext,
    batches: SplitBatches,
    batch_payloads: tuple[tuple[bytes, bytes], ...],
) -> tuple[float, float]:
    """Execute canonical 128-step BF16 training and return held-out loss and accuracy."""
    settings = context.settings
    model = settings.model_configuration
    workload = settings.workload_configuration
    optimizer = optimizer_configuration(settings, context.optimizer_variant)
    execution = canonical_execution(settings.reference_numeric_mode)
    train_configuration = ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=model,
        workload_configuration=workload,
        optimizer_configuration=optimizer,
        execution_configuration=execution,
    )
    train_digest = configuration_sha256(serialize_configuration(train_configuration))
    parameters: Mapping[str, FloatTensor] = context.initial_registry
    state = context.initial_state
    batch_size = workload.batch_size
    freeze = FreezeSelection(update_cohort_ordinals=())
    scenario_variant = _SCENARIO_VARIANTS[context.optimizer_variant]
    for step_index in range(settings.step_count):
        start = step_index * batch_size
        stop = start + batch_size
        input_bytes, target_bytes = batch_payloads[step_index]
        execution_result = execute_training_step(
            ScenarioTrainingRequest(
                graph_request=ScenarioGraphRequest(
                    graph_configuration=model,
                    workload_configuration=workload,
                    variant_id=scenario_variant,
                    parameter_registry=parameters,
                    input_tensor=batches.train_images[start:stop],
                    target=cast(Target, batches.train_labels[start:stop]),
                    numeric_mode=settings.reference_numeric_mode,
                    batch_identity=f"step_{step_index:04d}",
                    configuration_sha256=train_digest,
                ),
                optimizer_configuration=optimizer,
                optimizer_state=state,
                freeze_selection=freeze,
                phase_context=optimizer_phase_context(train_digest, input_bytes, target_bytes),
            )
        )
        parameters = execution_result.optimizer_step.parameter_registry
        state = execution_result.optimizer_step.optimizer_state
    return _evaluate_heldout_metrics(settings, execution, parameters, batches)
