"""Binary32 parameter and moment snapshot adapters for completed resets."""

from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.diagnostics import (
    CompletedResetBinary32Payload,
    CompletedResetMomentSnapshot,
    CompletedResetParameterSnapshot,
    CompletedResetValidationRule,
)
from kamerton_mojo.diagnostics.completed_reset_primitives import (
    _hash_binary32,
)
from kamerton_mojo.optimizer import (
    OptimizerMomentKind,
    OptimizerStateAndLedger,
)
from tests.optimizer.reset.optimizer_reset_action_support import (
    _CpuResetOutcome,
)


def _binary_payload(
    values: List[UInt32],
) raises -> CompletedResetBinary32Payload:
    var digest: String
    try:
        digest = _hash_binary32(
            values, CompletedResetValidationRule.snapshot_payload
        )
    except error:
        raise Error("unexpected_completed_hash_refusal:" + error.identifier())
    return CompletedResetBinary32Payload(values, digest)


def _binary_moment(
    values: List[UInt32],
) raises -> CompletedResetMomentSnapshot:
    var payload = _binary_payload(values)
    return CompletedResetMomentSnapshot.binary32(
        payload.bits(), payload.sha256()
    )


def _parameter_bits_before(
    source: _EngineParameterSource,
    parameter_index: UInt64,
    element_count: UInt64,
) raises -> List[UInt32]:
    var values = List[UInt32](capacity=Int(element_count))
    for logical_index in range(Int(element_count)):
        try:
            values.append(
                UInt32(
                    source.parameter_logical_bits_at(
                        parameter_index, UInt64(logical_index)
                    )
                )
            )
        except error:
            raise Error(
                "unexpected_completed_parameter_refusal:" + error.identifier()
            )
    return values^


def _parameter_bits_after(
    outcome: _CpuResetOutcome,
    parameter_index: UInt64,
    element_count: UInt64,
) raises -> List[UInt32]:
    var values = List[UInt32](capacity=Int(element_count))
    var bits: List[UInt64]
    try:
        bits = outcome.source._engine.parameter_storage_bits_at(parameter_index)
    except error:
        raise Error(
            "unexpected_completed_candidate_refusal:" + error.identifier()
        )
    for logical_index in range(Int(element_count)):
        values.append(UInt32(bits[logical_index]))
    return values^


@fieldwise_init
struct _ParameterDescriptorExtent(Movable):
    var descriptor: ParameterShapeDescriptor
    var dimensions: List[UInt64]
    var element_count: UInt64


def _descriptor_extent(
    plan: ParameterShapePlan,
    parameter_index: Int,
    refusal_prefix: String,
) raises -> _ParameterDescriptorExtent:
    try:
        var descriptor = plan.descriptor_at(Int64(parameter_index))
        var dimensions = descriptor.shape().dimensions()
        var element_count = descriptor.shape().checked_element_count()
        return _ParameterDescriptorExtent(
            descriptor^, dimensions^, element_count
        )
    except error:
        raise Error(refusal_prefix + error.identifier())


def _build_parameter_snapshot(
    extent: _ParameterDescriptorExtent,
    parameter_bits: List[UInt32],
    first_bits: List[UInt32],
    second_bits: List[UInt32],
) raises -> CompletedResetParameterSnapshot:
    var parameter = _binary_payload(parameter_bits)
    var first = _binary_moment(first_bits)
    var second = _binary_moment(second_bits)
    return CompletedResetParameterSnapshot(
        extent.descriptor.canonical_name(),
        extent.dimensions,
        parameter^,
        first^,
        second^,
    )


def _before_parameters(
    plan: ParameterShapePlan,
    source: _EngineParameterSource,
    current: OptimizerStateAndLedger,
) raises -> List[CompletedResetParameterSnapshot]:
    var parameters = List[CompletedResetParameterSnapshot](
        capacity=Int(plan.descriptor_count())
    )
    for parameter_index in range(Int(plan.descriptor_count())):
        var extent = _descriptor_extent(
            plan,
            parameter_index,
            "unexpected_completed_before_descriptor_refusal:",
        )
        var first_bits: List[UInt32]
        var second_bits: List[UInt32]
        try:
            first_bits = current.moment_fp32_bits_at(
                UInt64(parameter_index), OptimizerMomentKind.first
            )
            second_bits = current.moment_fp32_bits_at(
                UInt64(parameter_index), OptimizerMomentKind.second
            )
        except error:
            raise Error(
                "unexpected_completed_before_refusal:" + error.identifier()
            )
        parameters.append(
            _build_parameter_snapshot(
                extent,
                _parameter_bits_before(
                    source, UInt64(parameter_index), extent.element_count
                ),
                first_bits,
                second_bits,
            )
        )
    return parameters^


def _after_parameters(
    plan: ParameterShapePlan,
    outcome: _CpuResetOutcome,
    fault: UInt8,
) raises -> List[CompletedResetParameterSnapshot]:
    var parameters = List[CompletedResetParameterSnapshot](
        capacity=Int(plan.descriptor_count())
    )
    for parameter_index in range(Int(plan.descriptor_count())):
        var extent = _descriptor_extent(
            plan,
            parameter_index,
            "unexpected_completed_after_descriptor_refusal:",
        )
        var first_bits: List[UInt32]
        var second_bits: List[UInt32]
        try:
            ref step = outcome.state_and_ledger
            first_bits = step.moment_fp32_bits_at(
                UInt64(parameter_index), OptimizerMomentKind.first
            )
            second_bits = step.moment_fp32_bits_at(
                UInt64(parameter_index), OptimizerMomentKind.second
            )
        except error:
            raise Error(
                "unexpected_completed_after_refusal:" + error.identifier()
            )
        var parameter_bits = _parameter_bits_after(
            outcome, UInt64(parameter_index), extent.element_count
        )
        if fault == 2 and parameter_index == 0:
            parameter_bits[0] = parameter_bits[0] ^ UInt32(1)
        if fault == 5 and parameter_index == 2:
            parameter_bits[2] = parameter_bits[2] ^ UInt32(1)
        if fault == 3 and parameter_index == 2:
            first_bits[2] = UInt32(0x3F000000)
        parameters.append(
            _build_parameter_snapshot(
                extent, parameter_bits, first_bits, second_bits
            )
        )
    return parameters^
