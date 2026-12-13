"""The inventory projection shares full authenticated TensorPack validation."""

import hashlib
import struct

import pytest

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import (
    ResourceBudget,
    TensorPackFormatError,
    TensorRecord,
    encode,
    read_tensor_pack_inventory,
)

_BUDGET = ResourceBudget(4096, 8, 2048)


class WhenTheExistingReaderProjectsPhysicalExtents:
    def should_report_exact_sorted_payload_slices_and_registered_dtype_codes(self) -> None:
        # Given: unsorted records containing exact signed-zero and BF16 storage words
        records = (
            TensorRecord("b", ElementDataType.BF16, (2,), b"\x00\x80\x01\x00"),
            TensorRecord("a", ElementDataType.FP32, (), struct.pack("<I", 0x8000_0000)),
        )
        payload = encode(records, _BUDGET)
        # When: the existing reader validates and projects the complete file
        extents = read_tensor_pack_inventory(payload, hashlib.sha256(payload).hexdigest(), _BUDGET)
        # Then: physical order, registered dtypes and absolute payload slices match
        assert [(item.name, item.dtype_code, item.shape) for item in extents] == [
            ("a", 1, ()),
            ("b", 4, (2,)),
        ]
        for record, extent in zip(reversed(records), extents, strict=True):
            assert extent.payload_offset_bytes % 64 == 0
            assert (
                payload[
                    extent.payload_offset_bytes : extent.payload_offset_bytes
                    + extent.payload_byte_count
                ]
                == record.payload
            )

    @pytest.mark.parametrize(
        "mutation", ["sha", "crc", "padding", "eof"], ids=["sha", "crc", "padding", "eof"]
    )
    def should_never_publish_inventory_from_an_invalid_complete_file(self, mutation: str) -> None:
        # Given: one corrupted authentication, payload, padding or EOF condition
        payload = encode((TensorRecord("a", ElementDataType.FP32, (), b"\x00" * 4),), _BUDGET)
        changed = bytearray(payload)
        if mutation == "crc":
            changed[-1] ^= 1
        elif mutation == "padding":
            changed[-5] = 1
        elif mutation == "eof":
            changed.append(0)
        digest = "00" * 32 if mutation == "sha" else hashlib.sha256(changed).hexdigest()
        # When: inventory uses the complete existing reader
        # Then: no partial metadata escapes any failed check
        with pytest.raises(TensorPackFormatError):
            read_tensor_pack_inventory(bytes(changed), digest, _BUDGET)
