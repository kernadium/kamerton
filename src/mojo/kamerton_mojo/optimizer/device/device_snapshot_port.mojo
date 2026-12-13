"""Optimizer-owned terminal snapshot requests and raw transport receipts."""

from std.collections import List
from kamerton_mojo.optimizer.state import (
    OptimizerState,
    OptimizerMomentStorageKind,
)


@fieldwise_init
struct _OptimizerDeviceSnapshotParameter(Movable):
    var canonical_name: String
    var fp32: Bool


@fieldwise_init
struct _OptimizerDeviceSnapshotRequest(Movable):
    var parameters: List[_OptimizerDeviceSnapshotParameter]


@fieldwise_init
struct _OptimizerDeviceMomentSnapshot(Movable):
    var first_bits: List[UInt32]
    var second_bits: List[UInt32]
    var first_codes: List[UInt8]
    var second_codes: List[UInt8]
    var first_scale_bits: List[UInt32]
    var second_scale_bits: List[UInt32]


@fieldwise_init
struct _OptimizerDeviceSnapshotReceipt(Movable):
    var moments: List[_OptimizerDeviceMomentSnapshot]
    var first_beta_product_bits: List[UInt32]
    var second_beta_product_bits: List[UInt32]
    var update_count: UInt64


def _device_snapshot_request(
    state: OptimizerState,
) -> _OptimizerDeviceSnapshotRequest:
    var parameters = List[_OptimizerDeviceSnapshotParameter]()
    for index in range(Int(state.parameter_state_count())):
        ref parameter = state._parameter_states[index]
        parameters.append(
            _OptimizerDeviceSnapshotParameter(
                parameter.canonical_name(),
                parameter._first_moment.storage_kind()
                == OptimizerMomentStorageKind.fp32,
            )
        )
    return _OptimizerDeviceSnapshotRequest(parameters^)


def _adopt_device_snapshot(
    mut state: OptimizerState,
    request: _OptimizerDeviceSnapshotRequest,
    var receipt: _OptimizerDeviceSnapshotReceipt,
) raises:
    if len(request.parameters) != Int(state.parameter_state_count()) or len(
        receipt.moments
    ) != len(request.parameters):
        raise Error("max_gpu_checkpoint:moment_inventory_refused")
    for index in range(len(receipt.moments)):
        ref parameter = state._parameter_states[index]
        ref expected = request.parameters[index]
        if parameter.canonical_name() != expected.canonical_name:
            raise Error("max_gpu_checkpoint:moment_name_refused")
        if (
            parameter._first_moment.storage_kind()
            == OptimizerMomentStorageKind.fp32
        ) != expected.fp32:
            raise Error("max_gpu_checkpoint:moment_storage_refused")
    # Authenticate all descriptors before moving logical storage. Tail removal
    # transfers the captured Lists without another full-state host copy.
    for index in range(len(receipt.moments) - 1, -1, -1):
        ref parameter = state._parameter_states[index]
        var raw = receipt.moments.pop()
        if request.parameters[index].fp32:
            parameter._first_moment._fp32_bits = raw.first_bits^
            raw.first_bits = List[UInt32]()
            parameter._second_moment._fp32_bits = raw.second_bits^
            raw.second_bits = List[UInt32]()
        else:
            parameter._first_moment._q8_codes = raw.first_codes^
            raw.first_codes = List[UInt8]()
            parameter._second_moment._q8_codes = raw.second_codes^
            raw.second_codes = List[UInt8]()
            parameter._first_moment._q8_scale_bits = raw.first_scale_bits^
            raw.first_scale_bits = List[UInt32]()
            parameter._second_moment._q8_scale_bits = raw.second_scale_bits^
            raw.second_scale_bits = List[UInt32]()
    state._cohort_ages._first_beta_product_bits = (
        receipt.first_beta_product_bits^
    )
    receipt.first_beta_product_bits = List[UInt32]()
    state._cohort_ages._second_beta_product_bits = (
        receipt.second_beta_product_bits^
    )
    receipt.second_beta_product_bits = List[UInt32]()
    state._cohort_ages._update_count = receipt.update_count
