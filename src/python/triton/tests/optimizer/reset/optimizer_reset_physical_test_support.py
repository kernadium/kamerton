"""Physical ROCm proofs for complete python_triton optimizer reset transactions."""

from typing import Literal

import numpy as np
import torch
from kamerton_canonical.engine import (
    NeuronResetSliceAddress,
    NeuronResetWeightSlices,
    materialize_neuron_reset_weights,
)
from kamerton_canonical.optimizer.state_persistence.codec import (
    BlockwiseMomentEncoding,
    decode_moment,
    encode_first_moment,
    encode_second_moment,
)
from kamerton_python_test_support.reset_parameters import assert_selected_reset_parameters
from numpy.typing import NDArray

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ParameterShapeDescriptor,
)
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import ParameterRegistry
from kamerton_triton.optimizer import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerState,
)
from kamerton_triton.runner.reset.optimizer_reset import OptimizerResetPublication
from tests.optimizer.reset.optimizer_reset_test_support import (
    canonical_model_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_input,
)

type FloatArray = NDArray[np.float32]
type UInt8Array = NDArray[np.uint8]
type MomentKind = Literal["signed_first_moment", "unsigned_second_moment"]
type Q8MomentBytes = tuple[UInt8Array, FloatArray, UInt8Array, FloatArray]

_Q8_BLOCK = 256  # contract: OPT-STATE-001 tensor-local q8 block size.


def _array(view: TensorView) -> FloatArray:
    return np.array(
        torch_backend.logical_tensor(view).detach().cpu().numpy(),
        dtype=np.float32,
        order="C",
        copy=True,
    )


def _parameter_arrays(parameters: ParameterRegistry) -> dict[str, FloatArray]:
    return {entry.name.canonical_name: _array(entry.tensor_view) for entry in parameters}


def _assert_parameter_arrays_equal(
    actual: dict[str, FloatArray],
    expected: dict[str, FloatArray],
) -> None:
    assert tuple(actual) == tuple(expected)
    for name, actual_value in actual.items():
        np.testing.assert_array_equal(actual_value, expected[name])


def _fill_binary32_state(state: OptimizerState) -> None:
    for parameter_number, parameter in enumerate(state.parameter_states):
        for value, moment in (
            (np.float32(0.125 + parameter_number / 64), parameter.first_moment),
            (np.float32(0.25 + parameter_number / 64), parameter.second_moment),
        ):
            if type(moment) is Binary32MomentState:
                torch_backend.logical_tensor(moment.values.tensor_view).fill_(float(value))
    torch_backend.logical_tensor(state.cohort_ages.first_beta_product.tensor_view).fill_(0.5)
    torch_backend.logical_tensor(state.cohort_ages.second_beta_product.tensor_view).fill_(0.25)


def _set_q8(moment: BlockwiseQ8MomentState, encoding: BlockwiseMomentEncoding) -> None:
    code = torch_backend.logical_tensor(moment.moment_code.tensor_view)
    scale = torch_backend.logical_tensor(moment.moment_scale.tensor_view)
    code.copy_(torch.tensor(encoding.moment_code, dtype=torch.uint8, device=code.device))
    scale.copy_(torch.tensor(encoding.moment_scale, dtype=torch.float32, device=scale.device))


def _q8_encoding(moment: BlockwiseQ8MomentState, kind: MomentKind) -> BlockwiseMomentEncoding:
    code = np.array(
        torch_backend.logical_tensor(moment.moment_code.tensor_view).detach().cpu().numpy(),
        dtype=np.uint8,
        order="C",
        copy=True,
    )
    scale = _array(moment.moment_scale.tensor_view)
    return BlockwiseMomentEncoding(kind=kind, moment_code=code, moment_scale=scale)


def _expected_material(
    configuration: AdmittedConfiguration,
) -> NeuronResetWeightSlices:
    return materialize_neuron_reset_weights(
        configuration=canonical_model_configuration(configuration),
        initialization_input=initialization_input(),
        slice_address=NeuronResetSliceAddress(
            block_number=0,
            intermediate_index=1,
            neuron_reset_generation=1,
        ),
    )


def _assert_reset_parameters(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
) -> None:
    expected = _expected_material(configuration)
    by_role: dict[str, FloatArray] = {
        entry.descriptor.graph_role: _array(entry.tensor_view)
        for entry in parameters
        if entry.descriptor.block_ordinal == 0
    }
    assert_selected_reset_parameters(by_role, expected)


def _selected_slice(
    descriptor: ParameterShapeDescriptor,
    intermediate_index: int,
) -> tuple[int, ...]:
    rows, columns = descriptor.shape.dimensions
    if descriptor.graph_role == "block_down_projection_weight":
        return tuple(row * columns + intermediate_index for row in range(rows))
    start = intermediate_index * columns
    return tuple(range(start, start + columns))


def _prepare_hybrid_q8_state(
    state: OptimizerState,
) -> tuple[dict[str, tuple[FloatArray, FloatArray]], dict[str, Q8MomentBytes]]:
    expected: dict[str, tuple[FloatArray, FloatArray]] = {}
    before_bytes: dict[str, Q8MomentBytes] = {}
    for parameter in state.parameter_states:
        if parameter.descriptor.graph_role not in (
            "block_up_projection_weight",
            "block_gate_projection_weight",
            "block_down_projection_weight",
        ):
            continue
        assert type(parameter.first_moment) is BlockwiseQ8MomentState
        assert type(parameter.second_moment) is BlockwiseQ8MomentState
        count = parameter.descriptor.shape.checked_element_count
        shape = parameter.descriptor.shape.dimensions
        first = np.linspace(-0.75, 1.0, count, dtype=np.float32).reshape(shape)
        second = np.linspace(0.125, 1.0, count, dtype=np.float32).reshape(shape)
        first_encoding = encode_first_moment(first)
        second_encoding = encode_second_moment(second)
        _set_q8(parameter.first_moment, first_encoding)
        _set_q8(parameter.second_moment, second_encoding)
        decoded_first = np.array(decode_moment(first_encoding), copy=True)
        decoded_second = np.array(decode_moment(second_encoding), copy=True)
        for selected_index in (1, 2):
            selected = _selected_slice(parameter.descriptor, selected_index)
            decoded_first.reshape(-1)[list(selected)] = np.float32(0.0)
            decoded_second.reshape(-1)[list(selected)] = np.float32(0.0)
        name = parameter.descriptor.name.canonical_name
        expected[name] = decoded_first, decoded_second
        before_bytes[name] = (
            np.array(first_encoding.moment_code, copy=True),
            np.array(first_encoding.moment_scale, copy=True),
            np.array(second_encoding.moment_code, copy=True),
            np.array(second_encoding.moment_scale, copy=True),
        )
    _fill_binary32_state(state)
    return expected, before_bytes


def _assert_hybrid_q8_reset(
    result: OptimizerResetPublication,
    expected: dict[str, tuple[FloatArray, FloatArray]],
    before_bytes: dict[str, Q8MomentBytes],
) -> None:
    for parameter in result.state_and_ledger.optimizer_state.parameter_states:
        name = parameter.descriptor.name.canonical_name
        if name not in expected:
            continue
        assert type(parameter.first_moment) is BlockwiseQ8MomentState
        assert type(parameter.second_moment) is BlockwiseQ8MomentState
        first_encoding = _q8_encoding(parameter.first_moment, "signed_first_moment")
        second_encoding = _q8_encoding(parameter.second_moment, "unsigned_second_moment")
        prior = before_bytes[name]
        expected_first = _expected_reset_encoding(
            parameter.descriptor,
            expected[name][0],
            BlockwiseMomentEncoding(
                kind="signed_first_moment", moment_code=prior[0], moment_scale=prior[1]
            ),
        )
        expected_second = _expected_reset_encoding(
            parameter.descriptor,
            expected[name][1],
            BlockwiseMomentEncoding(
                kind="unsigned_second_moment", moment_code=prior[2], moment_scale=prior[3]
            ),
        )
        np.testing.assert_array_equal(first_encoding.moment_code, expected_first.moment_code)
        np.testing.assert_array_equal(first_encoding.moment_scale, expected_first.moment_scale)
        np.testing.assert_array_equal(second_encoding.moment_code, expected_second.moment_code)
        np.testing.assert_array_equal(second_encoding.moment_scale, expected_second.moment_scale)
        np.testing.assert_array_equal(decode_moment(first_encoding), decode_moment(expected_first))
        np.testing.assert_array_equal(
            decode_moment(second_encoding), decode_moment(expected_second)
        )
        if parameter.descriptor.graph_role != "block_down_projection_weight":
            np.testing.assert_array_equal(
                first_encoding.moment_code.reshape(-1)[256:], prior[0].reshape(-1)[256:]
            )
            np.testing.assert_array_equal(first_encoding.moment_scale[1:], prior[1][1:])
            np.testing.assert_array_equal(
                second_encoding.moment_code.reshape(-1)[256:], prior[2].reshape(-1)[256:]
            )
            np.testing.assert_array_equal(second_encoding.moment_scale[1:], prior[3][1:])


def _expected_reset_encoding(
    descriptor: ParameterShapeDescriptor,
    logical: FloatArray,
    previous: BlockwiseMomentEncoding,
) -> BlockwiseMomentEncoding:
    """Encode reset-intersecting blocks once and preserve every other original byte."""

    touched_elements = [
        index for selected_index in (1, 2) for index in _selected_slice(descriptor, selected_index)
    ]
    return reencode_touched_blocks(previous, logical, touched_elements)


def reencode_touched_blocks(
    previous: BlockwiseMomentEncoding, logical: FloatArray, touched_elements: list[int]
) -> BlockwiseMomentEncoding:
    """Re-encode every q8 block a touched element falls in; keep every other original byte."""

    codes = np.array(previous.moment_code, copy=True)
    scales = np.array(previous.moment_scale, copy=True)
    encode = encode_first_moment if previous.kind == "signed_first_moment" else encode_second_moment
    for block_number in sorted({index // _Q8_BLOCK for index in touched_elements}):
        start = block_number * _Q8_BLOCK
        stop = min(start + _Q8_BLOCK, logical.size)
        encoded = encode(logical.reshape(-1)[start:stop])
        codes.reshape(-1)[start:stop] = encoded.moment_code
        scales[block_number] = encoded.moment_scale[0]
    return BlockwiseMomentEncoding(kind=previous.kind, moment_code=codes, moment_scale=scales)
