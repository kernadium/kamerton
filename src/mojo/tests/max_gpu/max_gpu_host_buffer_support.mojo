"""Host-buffer copy and bit-extraction helpers shared by MAX GPU unit tests."""

from std.collections import List
from std.memory import bitcast
from max.gpu.host import HostBuffer


def _copy_to_host_buffer(
    values: List[Float32], mut host_buffer: HostBuffer[DType.float32]
):
    for index in range(len(values)):
        host_buffer[index] = values[index]


def _copy_bfloat16_bits_to_host_buffer(
    values: List[UInt16], mut host_buffer: HostBuffer[DType.bfloat16]
):
    for index in range(len(values)):
        host_buffer[index] = bitcast[DType.bfloat16](values[index])


def _result_storage_bits(
    host_buffer: HostBuffer[DType.float32], count: Int
) -> List[UInt64]:
    var result = List[UInt64](capacity=count)
    for index in range(count):
        result.append(UInt64(bitcast[DType.uint32](host_buffer[index])))
    return result^


def _bfloat16_result_storage_bits(
    host_buffer: HostBuffer[DType.bfloat16], count: Int
) -> List[UInt64]:
    var result = List[UInt64](capacity=count)
    for index in range(count):
        result.append(UInt64(bitcast[DType.uint16](host_buffer[index])))
    return result^
