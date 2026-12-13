"""Bit-exact scalar buffer helpers for core CPU kernel numeric edge tests."""

from std.collections import List
from std.testing import assert_equal

from kamerton_mojo.configuration import (
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine.cpu_forward_ops import _CpuWorkspace


def f32_from_bits(words: List[UInt32]) -> List[Float32]:
    var out = List[Float32](length=len(words), fill=Float32(0.0))
    var raw = out.unsafe_ptr().unsafe_bitcast[UInt32]()
    for idx in range(len(words)):
        raw.unsafe_offset(idx)[] = words[idx]
    return out^


def bf16_from_bits(words: List[UInt16]) -> List[BFloat16]:
    var out = List[BFloat16](length=len(words), fill=BFloat16(0.0))
    var raw = out.unsafe_ptr().unsafe_bitcast[UInt16]()
    for idx in range(len(words)):
        raw.unsafe_offset(idx)[] = words[idx]
    return out^


def assert_f32_bits(actual: List[Float32], expected: List[UInt32]) raises:
    assert_equal(len(actual), len(expected))
    var raw = actual.unsafe_ptr().unsafe_bitcast[UInt32]()
    for idx in range(len(expected)):
        assert_equal(raw.unsafe_offset(idx)[], expected[idx])


def assert_bf16_bits(actual: List[BFloat16], expected: List[UInt16]) raises:
    assert_equal(len(actual), len(expected))
    var raw = actual.unsafe_ptr().unsafe_bitcast[UInt16]()
    for idx in range(len(expected)):
        assert_equal(raw.unsafe_offset(idx)[], expected[idx])


def cpu_test_workspace[dtype: DType]() raises -> _CpuWorkspace[dtype]:
    try:
        var model = ModelConfiguration(8, 8, 8, 1, 8, True, 1e-6)
        var workload = WorkloadConfiguration(8, Optional[LossIdentity]())
        return _CpuWorkspace[dtype](model, workload)
    except _:
        raise Error("cpu_test_workspace_init_failed")
