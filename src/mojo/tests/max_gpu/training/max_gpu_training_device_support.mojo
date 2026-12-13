"""Synchronized typed physical device observations for resident training fixtures."""

from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
)
from std.memory import (
    bitcast,
)
from std.testing import (
    assert_equal,
)


def _device_fp32_bits(
    context: DeviceContext, mut values: DeviceBuffer[DType.float32]
) raises -> List[UInt32]:
    var host = context.enqueue_create_host_buffer[DType.float32](len(values))
    context.enqueue_copy(dst_buf=host, src_buf=values)
    context.synchronize()
    var bits = List[UInt32](capacity=len(values))
    for index in range(len(values)):
        bits.append(bitcast[DType.uint32](host[index]))
    return bits^


def _device_uint8_values(
    context: DeviceContext, mut values: DeviceBuffer[DType.uint8]
) raises -> List[UInt8]:
    var host = context.enqueue_create_host_buffer[DType.uint8](len(values))
    context.enqueue_copy(dst_buf=host, src_buf=values)
    context.synchronize()
    var result = List[UInt8](capacity=len(values))
    for index in range(len(values)):
        result.append(host[index])
    return result^


def _store_fp32_bits(
    context: DeviceContext,
    mut destination: DeviceBuffer[DType.float32],
    bits: List[UInt32],
) raises:
    assert_equal(len(destination), len(bits))
    var host = context.enqueue_create_host_buffer[DType.float32](len(bits))
    context.synchronize()
    for index in range(len(bits)):
        host[index] = bitcast[DType.float32](bits[index])
    context.enqueue_copy(dst_buf=destination, src_buf=host)
    context.synchronize()


def _device_uint64(
    context: DeviceContext, mut values: DeviceBuffer[DType.uint64]
) raises -> UInt64:
    var host = context.enqueue_create_host_buffer[DType.uint64](1)
    context.enqueue_copy(dst_buf=host, src_buf=values)
    context.synchronize()
    return host[0]


def _store_uint64(
    context: DeviceContext,
    mut values: DeviceBuffer[DType.uint64],
    value: UInt64,
) raises:
    var host = context.enqueue_create_host_buffer[DType.uint64](1)
    context.synchronize()
    host[0] = value
    context.enqueue_copy(dst_buf=values, src_buf=host)
    context.synchronize()


def _zero_int32_buffer(
    context: DeviceContext,
) raises -> DeviceBuffer[DType.int32]:
    var host = context.enqueue_create_host_buffer[DType.int32](1)
    var device = context.enqueue_create_buffer[DType.int32](1)
    context.synchronize()
    host[0] = 0
    context.enqueue_copy(dst_buf=device, src_buf=host)
    context.synchronize()
    return device^


def _device_int32(
    context: DeviceContext, mut values: DeviceBuffer[DType.int32]
) raises -> Int32:
    var host = context.enqueue_create_host_buffer[DType.int32](1)
    context.enqueue_copy(dst_buf=host, src_buf=values)
    context.synchronize()
    return host[0]


def _filled_fp32_bits(element_count: Int) -> List[UInt32]:
    var bits = List[UInt32](capacity=element_count)
    for _ in range(element_count):
        bits.append(UInt32(0))
    return bits^
