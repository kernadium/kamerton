"""Current tensor-record decoding helpers for result-validation controls."""

from std.collections import List
from kamerton_mojo.tensorpack import TensorPack, TensorRecord


def _record(pack: TensorPack, name: String) raises -> TensorRecord:
    try:
        return pack.find(name)
    except error:
        raise Error(
            "validation_tensor_missing:" + name + ":" + error.identifier()
        )


def _u32_payload(record: TensorRecord) raises -> List[UInt32]:
    if record.element_data_type().identifier() != "fp32":
        raise Error("validation_tensor_dtype_mismatch:" + record.name())
    var payload = record.payload()
    var result = List[UInt32](capacity=Int(record.element_count()))
    for offset in range(0, len(payload), 4):
        result.append(
            UInt32(payload[offset])
            | (UInt32(payload[offset + 1]) << UInt32(8))
            | (UInt32(payload[offset + 2]) << UInt32(16))
            | (UInt32(payload[offset + 3]) << UInt32(24))
        )
    return result^


def _wide_bits(record: TensorRecord) raises -> List[UInt64]:
    var words = _u32_payload(record)
    var result = List[UInt64](capacity=len(words))
    for word in words:
        result.append(UInt64(word))
    return result^


def _bfloat16_storage_bits(record: TensorRecord) raises -> List[UInt64]:
    if record.element_data_type().identifier() != "bf16":
        raise Error("validation_tensor_dtype_mismatch:" + record.name())
    var payload = record.payload()
    var result = List[UInt64](capacity=Int(record.element_count()))
    for offset in range(0, len(payload), 2):
        result.append(
            UInt64(
                UInt16(payload[offset])
                | (UInt16(payload[offset + 1]) << UInt16(8))
            )
        )
    return result^
