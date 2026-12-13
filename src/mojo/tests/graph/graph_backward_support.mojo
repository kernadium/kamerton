"""Typed host graph fixtures shared by CPU and runner backward tests."""

from std.collections import List
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.model_backward_result import ModelBackwardResult
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.data_type import TensorView
from tests.graph.graph_forward_support import (
    _four_class_view,
    _initialize,
    _model,
)
from tests.tensor_view_support import _contiguous, _data_type, _fp32_bits


def _cpu_backward[
    dtype: DType
](
    mut engine: ModelEngine[CpuComputeBackend[dtype]],
    batch_identity: String,
) raises -> ModelBackwardResult:
    try:
        return engine.execute_backward(batch_identity)
    except error:
        raise Error("unexpected_graph_backward_refusal:" + error.message())


def _cpu_backward_refusal[
    dtype: DType
](
    mut engine: ModelEngine[CpuComputeBackend[dtype]],
    batch_identity: String,
) -> Tuple[Int32, String]:
    try:
        _ = engine.execute_backward(batch_identity)
    except error:
        return (error.exit_code(), error.message())
    return (Int32(0), String("not_refused"))


def _gradient_name(
    result: ModelBackwardResult, logical_index: UInt64
) -> String:
    return result.gradients[Int(logical_index)].canonical_name


def _gradient_shape(
    result: ModelBackwardResult, logical_index: UInt64
) -> List[UInt64]:
    return result.gradients[Int(logical_index)].dimensions.copy()


def _gradient_bits(
    result: ModelBackwardResult, logical_index: UInt64
) -> List[UInt64]:
    return result.gradients[Int(logical_index)].storage_bits.copy()


def _parameter_shape(
    engine: InitializedEngine, logical_index: UInt64
) raises -> List[UInt64]:
    try:
        return engine.parameter_shape_at(logical_index)
    except error:
        raise Error("unexpected_parameter_shape_refusal:" + error.identifier())


def _scalar_engine() raises -> InitializedEngine:
    return _initialize(
        _model(
            output_width=1,
            input_width=1,
            model_width=1,
            intermediate_width=1,
        )
    )


def _scalar_input() raises -> TensorView:
    return _contiguous(
        _fp32_bits([2]), [UInt64(1), UInt64(1)], _data_type("fp32")
    )


def _scalar_target(value: Float32 = 1.5) raises -> TensorView:
    return _contiguous(
        _fp32_bits([value]),
        [UInt64(1), UInt64(1)],
        _data_type("fp32"),
    )


def _four_class_target(view_case: Int) raises -> TensorView:
    return _four_class_view([0.1, -0.2, 0.3, -0.4], view_case)
