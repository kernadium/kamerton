"""Independent TensorPack v1 wire builders and refusal helpers for the foundation contract tests.

The builders follow the frozen TENSORPACK-001 field order and never read the production struct
constants, so a crafted fixture stops matching if production drifts from the wire format:
file header = 16-byte magic, u16 major, u16 minor, u32 tensor count, u32 payload alignment,
u32 flags; record = u16 name bytes, u8 data-type code, u8 rank, u32 flags, u64 element count,
u64 payload bytes, u32 payload CRC-32, u32 reserved, then one u64 per dimension, the ASCII name,
zero padding to the next 64-byte file offset, and the payload. Declared fields default to the
honest values; a test overrides exactly the one field its refusal is about.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass

from kamerton_triton.tensorpack import ResourceBudget, TensorPackFormatError

TENSORPACK_MAGIC = b"kamerton_tpk\x00\x00\x00\x00"
PAYLOAD_ALIGNMENT = 64
FP32_CODE = 1
UINT8_CODE = 5
UNSIGNED_64_MAXIMUM = (1 << 64) - 1


def budget(
    *,
    file_bytes: int = 1 << 20,
    tensor_count: int = 32,
    payload_bytes: int = 1 << 18,
) -> ResourceBudget:
    """Return a caller budget that admits every small fixture unless one limit is lowered."""

    return ResourceBudget(file_bytes, tensor_count, payload_bytes)


def sha256_hex(value: bytes) -> str:
    """Return the lowercase SHA-256 identity an honest caller would pass for these bytes."""

    return hashlib.sha256(value).hexdigest()


def capture_format_error(action: Callable[[], object]) -> TensorPackFormatError:
    """Run one TensorPack operation that must refuse and return its typed error."""

    try:
        action()
    except TensorPackFormatError as error:
        return error
    raise AssertionError("expected the TensorPack operation to refuse")


def file_header(tensor_count: int) -> bytes:
    """Encode the canonical v1.0 file header declaring ``tensor_count`` records."""

    return struct.pack("<16sHHIII", TENSORPACK_MAGIC, 1, 0, tensor_count, PAYLOAD_ALIGNMENT, 0)


@dataclass(frozen=True, slots=True)
class WireRecord:
    """One record's wire fields; ``None`` declarations are derived from the actual fields."""

    name: bytes
    shape: tuple[int, ...]
    payload: bytes
    dtype_code: int = UINT8_CODE
    declared_name_bytes: int | None = None
    declared_rank: int | None = None
    declared_element_count: int | None = None
    declared_payload_bytes: int | None = None

    def encoded_at(self, offset: int) -> bytes:
        """Encode this record as it appears when it starts at file ``offset``."""

        element_count = self.declared_element_count
        if element_count is None:
            element_count = 1
            for dimension in self.shape:
                element_count *= dimension
        header = struct.pack(
            "<HBBIQQII",
            len(self.name) if self.declared_name_bytes is None else self.declared_name_bytes,
            self.dtype_code,
            len(self.shape) if self.declared_rank is None else self.declared_rank,
            0,
            element_count,
            len(self.payload)
            if self.declared_payload_bytes is None
            else self.declared_payload_bytes,
            zlib.crc32(self.payload),
            0,
        )
        dimensions = b"".join(struct.pack("<Q", dimension) for dimension in self.shape)
        metadata = header + dimensions + self.name
        padding = bytes(-(offset + len(metadata)) % PAYLOAD_ALIGNMENT)
        return metadata + padding + self.payload


def wire_pack(*records: WireRecord, tensor_count: int | None = None) -> bytes:
    """Lay out a complete file; ``tensor_count`` overrides the declared record count."""

    encoded = bytearray(file_header(len(records) if tensor_count is None else tensor_count))
    for record in records:
        encoded += record.encoded_at(len(encoded))
    return bytes(encoded)


def payload_offset(record: WireRecord) -> int:
    """Return the file offset of the first record's payload in ``wire_pack(record)``."""

    return len(wire_pack(record)) - len(record.payload)
