"""Source-private TensorPack v1 wire primitives."""

from std.collections import List
from kamerton_mojo.tensorpack.crc32 import _crc32_host_raw_slice8

from kamerton_mojo.cryptography import (
    _digest_matches,
    _is_lowercase_sha256,
    _sha256_hex,
)
from kamerton_mojo.data_type import checked_add_u64
from kamerton_mojo.tensorpack.errors import TensorPackError
from kamerton_mojo.tensorpack.records import ResourceBudget


comptime _FILE_HEADER_BYTES = 32
comptime _MAGIC = "kamerton_tpk\0\0\0\0"
comptime _RECORD_HEADER_BYTES = 32
comptime _PAYLOAD_ALIGNMENT = UInt64(64)


def _checked_add_typed(
    left: UInt64, right: UInt64
) raises TensorPackError -> UInt64:
    return checked_add_u64(left, right, TensorPackError.invalid_format)


def _checked_add(left: UInt64, right: UInt64) raises TensorPackError -> UInt64:
    return checked_add_u64(left, right, TensorPackError.invalid_encode_request)


def _padding_for(offset: UInt64) -> UInt64:
    return (
        _PAYLOAD_ALIGNMENT - (offset % _PAYLOAD_ALIGNMENT)
    ) % _PAYLOAD_ALIGNMENT


def _payload_crc32(bytes: List[UInt8]) -> UInt32:
    if len(bytes) == 0:
        return UInt32(0)
    var ptr = bytes.unsafe_ptr().as_imm().unsafe_origin_cast[ImmutAnyOrigin]()
    var remainder = _crc32_host_raw_slice8(ptr, len(bytes), UInt32(0xFFFFFFFF))
    _ = len(bytes)
    return remainder ^ UInt32(0xFFFFFFFF)


def _budget_failure(
    file_bytes: UInt64,
    tensor_count: UInt64,
    payload_bytes: UInt64,
    budget: ResourceBudget,
) -> UInt8:
    if file_bytes > budget.maximum_file_bytes:
        return 1
    if tensor_count > UInt64(budget.maximum_tensor_count):
        return 2
    if payload_bytes > budget.maximum_total_payload_bytes:
        return 3
    return 0


def _require_budget(
    file_bytes: UInt64,
    tensor_count: UInt64,
    payload_bytes: UInt64,
    budget: ResourceBudget,
) raises TensorPackError:
    _require_budget_typed(file_bytes, tensor_count, payload_bytes, budget)


def _require_budget_typed(
    file_bytes: UInt64,
    tensor_count: UInt64,
    payload_bytes: UInt64,
    budget: ResourceBudget,
) raises TensorPackError:
    var failure = _budget_failure(
        file_bytes, tensor_count, payload_bytes, budget
    )
    if failure == 1:
        raise TensorPackError.file_resource_budget_exceeded
    if failure == 2:
        raise TensorPackError.tensor_count_resource_budget_exceeded
    if failure == 3:
        raise TensorPackError.payload_resource_budget_exceeded


def _write_unsigned(
    mut destination: List[UInt8], offset: Int, value: UInt64, width: Int
) raises TensorPackError:
    if (
        offset < 0
        or width < 0
        or offset > len(destination)
        or width > len(destination) - offset
    ):
        raise TensorPackError.invalid_encode_request
    for index in range(width):
        destination[offset + index] = UInt8(value >> UInt64(index * 8))


def _read_unsigned_typed(
    source: List[UInt8], offset: Int, width: Int
) raises TensorPackError -> UInt64:
    if (
        offset < 0
        or width < 0
        or offset > len(source)
        or width > len(source) - offset
    ):
        raise TensorPackError.invalid_format
    var result = UInt64(0)
    for index in range(width):
        result |= UInt64(source[offset + index]) << UInt64(index * 8)
    return result


def _require_sha256(
    bytes: List[UInt8], expected_sha256: String
) raises TensorPackError:
    if not _is_lowercase_sha256(expected_sha256):
        raise TensorPackError.invalid_expected_sha256
    var actual_text: String
    try:
        actual_text = _sha256_hex(bytes)
    except _:
        raise TensorPackError.hash_buffer_allocation_failed
    if not _digest_matches(actual_text, expected_sha256):
        raise TensorPackError.complete_file_sha256_mismatch
