"""SCEN-001 roster definitions and deterministic ordinary-fixture materialization."""

import hashlib
from dataclasses import dataclass, replace
from typing import Final, Literal, final

import numpy as np

from ...configuration import (
    AuthenticatedInitializationInput,
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
    decode_initialization_input,
    initialization_input_bytes,
)
from ...data_type import ClassTensor, FloatTensor, Target, immutable_float_tensor
from ...errors import CanonicalReferenceError
from ...random_number_generation import construct_stream, generate_words
from ...random_number_generation.philox_bulk import generate_centered_unit_f32_bytes

type OptimizerVariantChoice = Literal["adamw32", "hybrid_blockwise_adamw8bit"]

# Contract: SCEN-001 adopts this PRNG-001 initializer KAT seed for every logical fixture.
_SCENARIO_PARAMETER_SEED: Final = 0x0000_0000_0000_0123
_SCENARIO_INITIALIZATION_PAYLOAD: Final = initialization_input_bytes(_SCENARIO_PARAMETER_SEED)
_SCENARIO_INITIALIZATION_INPUT: Final = decode_initialization_input(
    _SCENARIO_INITIALIZATION_PAYLOAD,
    expected_byte_count=len(_SCENARIO_INITIALIZATION_PAYLOAD),
    expected_sha256=hashlib.sha256(_SCENARIO_INITIALIZATION_PAYLOAD).hexdigest(),
)
# Contract: SCEN-001 reserves independent streams for generated inputs and targets.
_INPUT_STREAM_BASE: Final = 0x2000_0000_0000_0000
_TARGET_STREAM_BASE: Final = 0x3000_0000_0000_0000


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioDefinition:
    """Describe one finite SCEN-001 roster row without materializing its bytes."""

    roster_id: str
    case_id: str
    variant_id: str
    graph_configuration: ModelConfiguration
    workload_configuration: WorkloadConfiguration
    initialization_input: AuthenticatedInitializationInput
    optimizer_variant: OptimizerVariantChoice | None
    input_stream_id: int | None
    target_stream_id: int | None
    golden_bearing: bool


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioFixture:
    """Own one generated logical input and target pair."""

    definition: ScenarioDefinition
    input_data: FloatTensor
    target: Target


def _standard_configuration(
    *,
    output_width: int,
    rms_epsilon: float,
    output_bias: bool,
) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=64,
        model_width=64,
        intermediate_width=170,
        block_count=2,
        output_width=output_width,
        rms_epsilon=rms_epsilon,
        output_bias=output_bias,
    )


def _standard_workload(loss_identity: LossIdentity) -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=4, loss_identity=loss_identity)


def _case_one_definitions(
    case_one_configuration: ModelConfiguration,
    case_one_cross_entropy: ModelConfiguration,
) -> tuple[ScenarioDefinition, ...]:
    return (
        ScenarioDefinition(
            roster_id="1a",
            case_id="case1_benign_graph_v1",
            variant_id="benign_mse_output_bias",
            graph_configuration=case_one_configuration,
            workload_configuration=_standard_workload("mean_squared_error"),
            initialization_input=_SCENARIO_INITIALIZATION_INPUT,
            optimizer_variant=None,
            input_stream_id=_INPUT_STREAM_BASE,
            target_stream_id=_TARGET_STREAM_BASE,
            golden_bearing=True,
        ),
        ScenarioDefinition(
            roster_id="1b",
            case_id="case1_benign_graph_v1",
            variant_id="benign_cross_entropy_biasless",
            graph_configuration=case_one_cross_entropy,
            workload_configuration=_standard_workload("softmax_cross_entropy"),
            initialization_input=_SCENARIO_INITIALIZATION_INPUT,
            optimizer_variant=None,
            input_stream_id=_INPUT_STREAM_BASE,
            target_stream_id=_TARGET_STREAM_BASE + 1,
            golden_bearing=True,
        ),
        ScenarioDefinition(
            roster_id="1-adv",
            case_id="case1_adversarial_single_apply_v1",
            variant_id="adversarial_cross_entropy_biasless_single_apply",
            graph_configuration=case_one_cross_entropy,
            workload_configuration=_standard_workload("softmax_cross_entropy"),
            initialization_input=_SCENARIO_INITIALIZATION_INPUT,
            optimizer_variant="adamw32",
            input_stream_id=None,
            target_stream_id=None,
            golden_bearing=True,
        ),
    )


def _training_definitions(
    training_epsilon: float,
    training_cross_entropy: ModelConfiguration,
) -> tuple[ScenarioDefinition, ...]:
    return (
        ScenarioDefinition(
            roster_id="2a",
            case_id="adamw32_four_apply_v1",
            variant_id="adamw32_mse_biasless",
            graph_configuration=replace(
                _standard_configuration(
                    output_width=64,
                    rms_epsilon=training_epsilon,
                    output_bias=False,
                ),
                block_count=3,  # SCEN-001: only unpaired 2a covers an interior block.
            ),
            workload_configuration=_standard_workload("mean_squared_error"),
            initialization_input=_SCENARIO_INITIALIZATION_INPUT,
            optimizer_variant="adamw32",
            input_stream_id=_INPUT_STREAM_BASE + 3,
            target_stream_id=_TARGET_STREAM_BASE + 3,
            golden_bearing=True,
        ),
        ScenarioDefinition(
            roster_id="2b",
            case_id="adamw32_four_apply_v1",
            variant_id="adamw32_cross_entropy_output_bias",
            graph_configuration=training_cross_entropy,
            workload_configuration=_standard_workload("softmax_cross_entropy"),
            initialization_input=_SCENARIO_INITIALIZATION_INPUT,
            optimizer_variant="adamw32",
            input_stream_id=_INPUT_STREAM_BASE + 4,
            target_stream_id=_TARGET_STREAM_BASE + 4,
            golden_bearing=True,
        ),
        ScenarioDefinition(
            roster_id="3",
            case_id="hybrid_q8_four_apply_v1",
            variant_id="hybrid_cross_entropy_output_bias",
            graph_configuration=training_cross_entropy,
            workload_configuration=_standard_workload("softmax_cross_entropy"),
            initialization_input=_SCENARIO_INITIALIZATION_INPUT,
            optimizer_variant="hybrid_blockwise_adamw8bit",
            input_stream_id=_INPUT_STREAM_BASE + 4,
            target_stream_id=_TARGET_STREAM_BASE + 4,
            golden_bearing=True,
        ),
    )


def _goldenless_definition(training_epsilon: float) -> ScenarioDefinition:
    return ScenarioDefinition(
        roster_id="4",
        case_id="measured_blas_dispatch_hedge_v1",
        variant_id="measured_blas_dispatch_hedge_v1",
        graph_configuration=ModelConfiguration(
            input_width=32,
            model_width=32,
            intermediate_width=48,
            block_count=1,
            output_width=16,
            rms_epsilon=training_epsilon,
            output_bias=True,
        ),
        workload_configuration=WorkloadConfiguration(
            batch_size=64, loss_identity="softmax_cross_entropy"
        ),
        initialization_input=_SCENARIO_INITIALIZATION_INPUT,
        optimizer_variant=None,
        input_stream_id=_INPUT_STREAM_BASE + 6,
        target_stream_id=_TARGET_STREAM_BASE + 6,
        golden_bearing=False,
    )


def _roster() -> tuple[ScenarioDefinition, ...]:
    dyadic_epsilon = 2.0**-20  # Contract: SCEN-001 case-one RMS epsilon is exactly 2^-20.
    training_epsilon = float(
        np.float32(1.0e-6)
    )  # Contract: the training-family epsilon materializes once as binary32.
    case_one_configuration = _standard_configuration(
        output_width=64,
        rms_epsilon=dyadic_epsilon,
        output_bias=True,
    )
    case_one_cross_entropy = _standard_configuration(
        output_width=64,
        rms_epsilon=dyadic_epsilon,
        output_bias=False,
    )
    training_cross_entropy = _standard_configuration(
        output_width=63,
        rms_epsilon=training_epsilon,
        output_bias=True,
    )
    return (
        *_case_one_definitions(case_one_configuration, case_one_cross_entropy),
        *_training_definitions(training_epsilon, training_cross_entropy),
        _goldenless_definition(training_epsilon),
    )


SCENARIO_DEFINITIONS: Final = _roster()


def scenario_definition(roster_id: str) -> ScenarioDefinition:
    """Return one exact roster definition or refuse an unknown identity."""

    if not isinstance(roster_id, str):
        raise CanonicalReferenceError("roster_id must be a string")
    for definition in SCENARIO_DEFINITIONS:
        if definition.roster_id == roster_id:
            return definition
    raise CanonicalReferenceError("roster_id is outside the SCEN-001 roster")


def generate_centered_unit_rows(
    *, stream_id: int, seed: int, row_count: int, width: int
) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    """Generate row_count x width binary32 centered-unit rows via canonical bulk PRNG-001."""
    if type(row_count) is not int or type(width) is not int or row_count < 0 or width < 0:
        raise CanonicalReferenceError("row_count and width must be non-negative integers")
    stream = construct_stream(stream_id=stream_id, seed=seed)
    element_count = row_count * width
    if element_count == 0:
        return np.empty((row_count, width), dtype=np.float32)
    raw = generate_centered_unit_f32_bytes(stream, element_count)
    return np.frombuffer(raw, dtype=np.dtype("<f4")).reshape((row_count, width)).copy()


def _centered_unit_tensor(*, stream_id: int, shape: tuple[int, ...]) -> FloatTensor:
    element_count = int(np.prod(shape, dtype=np.int64))
    values = generate_centered_unit_rows(
        stream_id=stream_id,
        seed=_SCENARIO_PARAMETER_SEED,
        row_count=element_count,
        width=1,
    ).reshape(shape)
    return immutable_float_tensor(values)


def _class_target(*, stream_id: int, batch_size: int, output_width: int) -> ClassTensor:
    stream = construct_stream(stream_id=stream_id, seed=_SCENARIO_PARAMETER_SEED)
    words = generate_words(
        stream,
        word_offset=0,
        word_count=batch_size,
    )
    values = np.fromiter(
        (((word >> 8) * output_width) >> 24 for word in words),
        dtype=np.uint32,
        count=batch_size,
    )
    return np.frombuffer(values.tobytes(order="C"), dtype=np.uint32)


def materialize_scenario_fixture(roster_id: str) -> ScenarioFixture:
    """Materialize one ordinary generated fixture; hostile raw bytes remain external artifacts."""

    return materialize_fixture(scenario_definition(roster_id))


def materialize_fixture(definition: ScenarioDefinition) -> ScenarioFixture:
    """Generate only logical operands for an explicit definition, never parameters or answers."""
    if type(definition) is not ScenarioDefinition:
        raise CanonicalReferenceError("fixture definition must be an exact ScenarioDefinition")
    if definition.input_stream_id is None or definition.target_stream_id is None:
        raise CanonicalReferenceError(
            "the adversarial roster row requires authenticated content-addressed raw artifacts"
        )
    configuration = definition.graph_configuration
    workload = definition.workload_configuration
    input_data = _centered_unit_tensor(
        stream_id=definition.input_stream_id,
        shape=(workload.batch_size, configuration.input_width),
    )
    target: Target
    if workload.loss_identity == "mean_squared_error":
        target = _centered_unit_tensor(
            stream_id=definition.target_stream_id,
            shape=(workload.batch_size, configuration.output_width),
        )
    else:
        target = _class_target(
            stream_id=definition.target_stream_id,
            batch_size=workload.batch_size,
            output_width=configuration.output_width,
        )
    return ScenarioFixture(definition=definition, input_data=input_data, target=target)
