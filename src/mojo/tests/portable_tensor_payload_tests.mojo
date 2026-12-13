"""Exact byte and refusal controls for the engine-owned explicit payload port."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
    portable_tensor_payloads,
)
from kamerton_mojo.engine.portable.portable_payload_encoding import (
    encode_portable_checkpoint_payload,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    write_tensor_pack,
)


def _fp32() raises -> ElementDataType:
    try:
        return ElementDataType.from_identifier("fp32")
    except error:
        raise Error(error.identifier())


def _reference_records() raises -> List[TensorRecord]:
    var records = List[TensorRecord]()
    var element = _fp32()
    var payload = List[UInt8]()
    payload.resize(8, UInt8(0))
    try:
        records.append(
            TensorRecord("layer.weight", element, [UInt64(2)], payload)
        )
    except error:
        raise Error(error.identifier())
    return records^


def _reference_pack(records: List[TensorRecord]) raises -> List[UInt8]:
    try:
        return write_tensor_pack(
            records,
            ResourceBudget(UInt64(Int32.MAX), UInt32.MAX, UInt64(Int32.MAX)),
        )
    except error:
        raise Error(error.identifier())


def test_should_preserve_exact_wire_bytes_when_payloads_cross_engine_port() raises:
    # Given: existing TensorPack records and their canonical serializer output.
    var records = _reference_records()
    var expected = _reference_pack(records)
    # When: the engine converts plain transport values and serializes at its boundary.
    var encoded = encode_portable_checkpoint_payload(
        portable_tensor_payloads(records)
    )
    # Then: no tensor byte, metadata order, padding or CRC changes.
    assert_equal(len(encoded[0]), len(expected))
    for index in range(len(expected)):
        assert_equal(encoded[0][index], expected[index])


def test_should_retain_owned_metadata_when_caller_buffers_change() raises:
    # Given: validated metadata and stored bytes for two fp32 elements.
    var dimensions: List[UInt64] = [2]
    var bytes = List[UInt8]()
    bytes.resize(8, UInt8(0))
    var value = PortableTensorPayload(
        "layer.weight", _fp32(), dimensions, bytes
    )
    # When: caller buffers and a returned payload copy are changed after admission.
    dimensions[0] = 7
    bytes[0] = 255
    var returned = value.payload()
    returned[1] = 255
    var copied = value.copy()
    # Then: retained plain values still match the validated ingress bytes and extent.
    assert_equal(value.shape()[0], 2)
    assert_equal(copied.element_count(), 2)
    assert_equal(value.payload()[0], 0)
    assert_equal(copied.payload()[1], 0)


def test_should_preserve_record_refusal_when_payload_extent_is_invalid() raises:
    # Given: a fp32 shape requiring eight bytes but only one stored byte.
    var refusal = String("not_refused")
    # When: invalid raw transport metadata reaches the engine-owned boundary.
    try:
        _ = PortableTensorPayload(
            "layer.weight", _fp32(), [UInt64(2)], [UInt8(0)]
        )
    except error:
        refusal = String(error)
    # Then: the existing TensorPack record rule still rejects that extent.
    assert_equal(refusal, "invalid_tensor_record")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
