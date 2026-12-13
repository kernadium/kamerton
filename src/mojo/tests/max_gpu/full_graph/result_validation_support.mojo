"""Synthetic result-validation controls; no calibration or route qualification."""

from std.collections import (
    List,
)
from std.math import (
    sqrt,
)
from std.memory import (
    bitcast,
)
from kamerton_mojo.data_type.finite_values import _validate_binary32_bits
from kamerton_mojo.tensorpack import (
    TensorPack,
    TensorRecord,
)
from tests.max_gpu.full_graph.result_storage_support import (
    _record,
    _wide_bits,
    _bfloat16_storage_bits,
)
from tests.max_gpu.full_graph.finite_error_norm import (
    _accumulate_finite_squared_error,
)


def _record_validation_predicate_failure(
    mut failures: List[String], role: String, message: String
):
    print("validation_predicate", role, "FAIL", message)
    failures.append(message)


def _collect_validation_condition(
    mut failures: List[String], role: String, holds: Bool, message: String
):
    if not holds:
        _record_validation_predicate_failure(failures, role, message)
        return
    print("validation_predicate", role, "PASS")


def _require_validation_predicate_success(failures: List[String]) raises:
    if len(failures) == 0:
        return
    var message = failures[0]
    for index in range(1, len(failures)):
        message += "\n" + failures[index]
    raise Error(message)


def _collect_absolute_error_limit(
    mut failures: List[String],
    role: String,
    candidate: List[UInt64],
    expected: TensorPack,
    concrete_absolute_floor: Float64,
):
    try:
        _require_absolute_error_limit(
            role, candidate, _record(expected, role), concrete_absolute_floor
        )
    except error:
        _record_validation_predicate_failure(failures, role, String(error))
        return
    print("validation_predicate", role, "PASS")


def _require_result_storage_structure[
    storage_bit_width: Int
](
    role: String,
    candidate: List[UInt64],
    expected_storage_bits: List[UInt64],
) raises:
    if len(candidate) != len(expected_storage_bits):
        raise Error("result_validation_shape_mismatch:" + role)
    var maximum_storage_bits = (UInt64(1) << UInt64(storage_bit_width)) - 1
    for index in range(len(candidate)):
        if candidate[index] > maximum_storage_bits:
            raise Error("result_validation_candidate_dtype_mismatch:" + role)
        try:
            # BF16 embeds exactly in FP32's high bits; FP32 keeps its payload.
            var shift = UInt32(32 - storage_bit_width)
            _validate_binary32_bits(UInt32(candidate[index]) << shift)
            _validate_binary32_bits(
                UInt32(expected_storage_bits[index]) << shift
            )
        except _:
            raise Error("result_validation_nonfinite:" + role)


def _collect_result_storage_structure[
    storage_bit_width: Int
](
    mut failures: List[String],
    role: String,
    candidate: List[UInt64],
    expected: TensorPack,
):
    try:
        var expected_bits: List[UInt64]
        comptime if storage_bit_width == 16:
            expected_bits = _bfloat16_storage_bits(_record(expected, role))
        else:
            expected_bits = _wide_bits(_record(expected, role))
        _require_result_storage_structure[storage_bit_width](
            role=role, candidate=candidate, expected_storage_bits=expected_bits
        )
    except error:
        _record_validation_predicate_failure(failures, role, String(error))
        return
    print("validation_predicate", role, "PASS")


def _require_absolute_error_limit(
    role: String,
    candidate: List[UInt64],
    expected: TensorRecord,
    concrete_absolute_floor: Float64,
) raises:
    var expected_bits = _wide_bits(expected)
    if len(candidate) != len(expected_bits):
        raise Error("result_validation_shape_mismatch:" + role)
    # Test-supplied absolute-error limit, never an approved conformance band.
    var squared_error_sum = Float64(0)
    for index in range(len(candidate)):
        if candidate[index] > UInt64(UInt32.MAX):
            raise Error("result_validation_candidate_dtype_mismatch:" + role)
        var observed = bitcast[DType.float32](UInt32(candidate[index]))
        var reference = bitcast[DType.float32](UInt32(expected_bits[index]))
        squared_error_sum = _accumulate_finite_squared_error[DType.float32](
            squared_error_sum,
            observed,
            reference,
            "result_validation_nonfinite:" + role,
        )
    var error_norm = sqrt(squared_error_sum)
    if error_norm * Float64(2) > concrete_absolute_floor:
        raise Error(
            "result_validation_concrete_floor_exceeded:"
            + role
            + ":"
            + String(error_norm)
            + ":"
            + String(concrete_absolute_floor)
        )
