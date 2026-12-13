"""Physical-state fixtures for python_jax optimizer reset tests."""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import numpy as np
from engine.parameters.initialization_authority_test_support import initialization_input
from kamerton_canonical.engine import (
    NeuronResetSliceAddress,
    NeuronResetWeightSlices,
    materialize_neuron_reset_weights,
)
from kamerton_canonical.optimizer.state_persistence.codec import (
    CODEC_BLOCK_SIZE,
    BlockwiseMomentEncoding,
    decode_moment,
    encode_first_moment,
    encode_second_moment,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from kamerton_python_test_support.reset_parameters import assert_selected_reset_parameters
from numpy.typing import NDArray

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import ConfigurationRecord, ParameterShapeDescriptor
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import ParameterRegistry
from kamerton_jax.optimizer import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerParameterMomentState,
    OptimizerState,
    OptimizerStateTensor,
)
from optimizer.persistence.optimizer_persistence_test_support import (
    OptimizerArtifactFixture,
    replace_records,
)

type FloatArray = NDArray[np.float32]
type UInt8Array = NDArray[np.uint8]
type Q8Pair = tuple[BlockwiseMomentEncoding, BlockwiseMomentEncoding]
type MomentKind = Literal["signed_first_moment", "unsigned_second_moment"]


def array(view: TensorView) -> NDArray[np.generic]:
    """Read one test-only device view into fresh host-owned storage."""

    return np.array(jax_backend.copy_to_host(view), order="C", copy=True)


def parameter_arrays(parameters: ParameterRegistry) -> dict[str, FloatArray]:
    """Capture one registry at a test-only inspection boundary."""

    return {
        entry.name.canonical_name: np.asarray(array(entry.tensor_view), dtype=np.float32)
        for entry in parameters
    }


def state_tensors(state: OptimizerState) -> tuple[OptimizerStateTensor, ...]:
    """Return complete state owners in parameter/inventory order."""

    result: list[OptimizerStateTensor] = []
    for parameter in state.parameter_states:
        for moment in (parameter.first_moment, parameter.second_moment):
            if type(moment) is BlockwiseQ8MomentState:
                result.extend((moment.moment_code, moment.moment_scale))
            else:
                assert type(moment) is Binary32MomentState
                result.append(moment.values)
    result.extend((state.cohort_ages.first_beta_product, state.cohort_ages.second_beta_product))
    return tuple(result)


def state_snapshot(state: OptimizerState) -> tuple[tuple[object, bytes], ...]:
    """Capture exact identities and bytes without exposing this in production."""

    return tuple(
        (
            tensor.tensor_view.descriptor.storage_identity,
            array(tensor.tensor_view).tobytes(order="C"),
        )
        for tensor in state_tensors(state)
    )


def _fp32_payload(record: TensorRecord) -> bytes:
    element_count = len(record.payload) // 4
    if ".first_moment" in record.name:
        value = np.float32(0.125)
    elif ".second_moment" in record.name:
        value = np.float32(0.25)
    elif record.name.endswith("first_beta_product"):
        value = np.float32(0.5)
    elif record.name.endswith("second_beta_product"):
        value = np.float32(0.25)
    else:
        return record.payload
    return np.full(element_count, value, dtype="<f4").tobytes(order="C")


def _q8_pairs(records: tuple[TensorRecord, ...]) -> dict[str, Q8Pair]:
    result: dict[str, Q8Pair] = {}
    for record in records:
        suffix = ".first_moment.moment_code"
        if not record.name.endswith(suffix):
            continue
        prefix = record.name[: -len(suffix)]
        element_count = len(record.payload)
        first = np.linspace(-0.75, 1.0, element_count, dtype=np.float32).reshape(record.shape)
        second = np.linspace(0.125, 1.0, element_count, dtype=np.float32).reshape(record.shape)
        result[prefix] = encode_first_moment(first), encode_second_moment(second)
    return result


def nonzero_artifact(fixture: OptimizerArtifactFixture) -> OptimizerArtifactFixture:
    """Replace fixture state with canonical nonzero fp32/q8 values."""

    q8_pairs = _q8_pairs(fixture.records)
    records: list[TensorRecord] = []
    for record in fixture.records:
        payload = record.payload
        if record.dtype is TensorDType.FP32:
            payload = _fp32_payload(record)
        for prefix, (first, second) in q8_pairs.items():
            if record.name == f"{prefix}.first_moment.moment_code":
                payload = first.moment_code.tobytes(order="C")
            elif record.name == f"{prefix}.first_moment.moment_scale":
                payload = first.moment_scale.astype("<f4", copy=False).tobytes(order="C")
            elif record.name == f"{prefix}.second_moment.moment_code":
                payload = second.moment_code.tobytes(order="C")
            elif record.name == f"{prefix}.second_moment.moment_scale":
                payload = second.moment_scale.astype("<f4", copy=False).tobytes(order="C")
        records.append(replace(record, payload=payload))
    return replace_records(fixture, tuple(records))


def expected_material(configuration: ConfigurationRecord) -> NeuronResetWeightSlices:
    """Materialize the independent shared reset values for selected neuron one."""

    return materialize_neuron_reset_weights(
        configuration=configuration.model_configuration,
        initialization_input=initialization_input(),
        slice_address=NeuronResetSliceAddress(
            block_number=0,
            intermediate_index=1,
            neuron_reset_generation=1,
        ),
    )


def assert_reset_parameters(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
) -> None:
    """Compare all three selected parameter slices to the shared material."""

    expected = expected_material(configuration)
    by_role: dict[str, FloatArray] = {
        entry.descriptor.graph_role: np.asarray(array(entry.tensor_view), dtype=np.float32)
        for entry in parameters
        if entry.descriptor.block_ordinal == 0
    }
    assert_selected_reset_parameters(by_role, expected)


def selected_offsets(
    descriptor: ParameterShapeDescriptor,
    indices: tuple[int, ...],
) -> tuple[int, ...]:
    """Map selected block neurons to flattened matrix storage offsets."""

    rows, columns = descriptor.shape.dimensions
    if descriptor.graph_role == "block_down_projection_weight":
        return tuple(row * columns + index for index in indices for row in range(rows))
    return tuple(
        offset for index in indices for offset in range(index * columns, (index + 1) * columns)
    )


def q8_encoding(
    moment: BlockwiseQ8MomentState,
    kind: MomentKind,
) -> BlockwiseMomentEncoding:
    """Capture one physical q8 pair into the shared immutable representation."""

    return BlockwiseMomentEncoding(
        kind=kind,
        moment_code=np.asarray(array(moment.moment_code.tensor_view), dtype=np.uint8),
        moment_scale=np.asarray(array(moment.moment_scale.tensor_view), dtype=np.float32),
    )


def expected_reset_q8(
    parameter: OptimizerParameterMomentState,
    indices: tuple[int, ...],
) -> Q8Pair:
    """Derive the reset q8 pair from the shared codec alone, never from engine output.

    The canonical reset re-encodes only the q8 blocks that hold an element of a reset cohort
    and keeps every other stored byte (``store_reset_payload`` and ``_encode_updated_q8_moment``
    in ``kamerton_canonical.optimizer.state_persistence``). A selected neuron's cohort owns
    exactly its up and gate rows and its down column (``update_cohort_ordinal`` in
    ``kamerton_canonical.optimizer.cohorts``): the offsets ``selected_offsets`` returns.
    """

    assert type(parameter.first_moment) is BlockwiseQ8MomentState
    assert type(parameter.second_moment) is BlockwiseQ8MomentState
    offsets = selected_offsets(parameter.descriptor, indices)
    return (
        _reset_q8_encoding(
            q8_encoding(parameter.first_moment, "signed_first_moment"),
            offsets,
            encode_first_moment,
        ),
        _reset_q8_encoding(
            q8_encoding(parameter.second_moment, "unsigned_second_moment"),
            offsets,
            encode_second_moment,
        ),
    )


def _reset_q8_encoding(
    stored: BlockwiseMomentEncoding,
    offsets: tuple[int, ...],
    encode: Callable[[FloatArray], BlockwiseMomentEncoding],
) -> BlockwiseMomentEncoding:
    """Zero the selected elements, then re-encode only the blocks that hold one of them."""

    logical = np.array(decode_moment(stored)).reshape(-1)
    logical[list(offsets)] = np.float32(0.0)
    codes = stored.moment_code.reshape(-1).copy()
    scales = stored.moment_scale.copy()
    for block in sorted({offset // CODEC_BLOCK_SIZE for offset in offsets}):
        start = block * CODEC_BLOCK_SIZE
        stop = min(start + CODEC_BLOCK_SIZE, logical.size)
        encoded = encode(logical[start:stop])
        codes[start:stop] = encoded.moment_code.reshape(-1)
        scales[block] = encoded.moment_scale[0]
    return BlockwiseMomentEncoding(
        kind=stored.kind,
        moment_code=codes.reshape(stored.moment_code.shape),
        moment_scale=scales,
    )


__all__ = [
    "array",
    "assert_reset_parameters",
    "expected_reset_q8",
    "nonzero_artifact",
    "parameter_arrays",
    "q8_encoding",
    "selected_offsets",
    "state_snapshot",
    "state_tensors",
]
