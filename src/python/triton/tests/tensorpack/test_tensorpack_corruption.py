"""Focused corruption tests for authenticated TensorPack v1 readers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from kamerton_canonical.runner.current_answers.placement import answer_directory

from kamerton_triton.tensorpack import (
    TensorPackFormatError,
    read_tensor_pack,
)
from tests.tensorpack import foundation_tensorpack_wire_test_support as wire_support

_FINAL_ROOT = Path(__file__).resolve().parents[5]
_RETAINED_SHA256 = "09302961a29f66ac7316a0267c040e2650906b5f02d8bf4e73786430c54df335"
_RETAINED_PATH = (
    answer_directory(_FINAL_ROOT, "docs/evidence/goldens/v1")
    / "objects/sha256/09"
    / _RETAINED_SHA256
)
_MAJOR_VERSION_OFFSET = 16
_ALIGNMENT_FIELD_OFFSET = 24
_FILE_FLAGS_OFFSET = 28
_FIRST_RECORD_FLAGS_OFFSET = 36
_FIRST_RECORD_RESERVED_OFFSET = 60
_FIRST_PAYLOAD_OFFSET = 128
_FIRST_PADDING_OFFSET = 80


def _digest(value: bytes | bytearray) -> str:
    return hashlib.sha256(value).hexdigest()


class WhenAuthenticatedTensorPackBytesAreCorrupted:
    def should_refuse_complete_sha_mismatch_when_expected_identity_is_changed(self) -> None:
        # Given: the retained object and a different well-formed expected digest
        retained = _RETAINED_PATH.read_bytes()
        expected = "1" + _RETAINED_SHA256[1:]

        # When: the unchanged object is decoded under the changed identity
        with pytest.raises(TensorPackFormatError, match="SHA-256 mismatch") as raised:
            read_tensor_pack(retained, expected, wire_support.budget())

        # Then: complete-file authentication refuses the mismatch
        assert "SHA-256 mismatch" in str(raised.value)

    def should_refuse_wrong_magic_when_header_identity_is_changed(self) -> None:
        # Given: an honestly reauthenticated object with adjacent wrong magic
        mutation = bytearray(_RETAINED_PATH.read_bytes())
        mutation[0] ^= 1

        # When: the decoder validates the file header
        with pytest.raises(TensorPackFormatError, match="magic") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the exact header-identity corruption is rejected
        assert "magic" in str(raised.value)

    def should_refuse_header_truncation_when_file_header_is_incomplete(self) -> None:
        # Given: an honestly authenticated source one byte shorter than the fixed file header
        mutation = _RETAINED_PATH.read_bytes()[:31]

        # When: the decoder attempts to retain the complete header
        with pytest.raises(TensorPackFormatError, match="truncated file header") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the header-level truncation stays inside the typed format boundary
        assert "file header" in str(raised.value)

    def should_refuse_payload_truncation_when_declared_extent_is_incomplete(self) -> None:
        # Given: an honestly authenticated source missing the final payload byte
        mutation = _RETAINED_PATH.read_bytes()[:-1]

        # When: the decoder validates the declared payload extent
        with pytest.raises(TensorPackFormatError, match="truncated tensor payload") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the payload-level truncation stays inside the typed format boundary
        assert "tensor payload" in str(raised.value)

    def should_refuse_unknown_version_when_major_version_is_changed(self) -> None:
        # Given: an honestly reauthenticated object with unsupported major version two
        mutation = bytearray(_RETAINED_PATH.read_bytes())
        mutation[_MAJOR_VERSION_OFFSET] = 2

        # When: the decoder validates the version pair
        with pytest.raises(TensorPackFormatError, match="version") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the persisted-version error is rejected before record parsing
        assert "version" in str(raised.value)

    def should_refuse_alignment_field_when_header_declares_noncanonical_value(self) -> None:
        # Given: an honestly reauthenticated object declaring 32-byte payload alignment
        mutation = bytearray(_RETAINED_PATH.read_bytes())
        mutation[_ALIGNMENT_FIELD_OFFSET] = 32

        # When: the decoder validates the frozen alignment field
        with pytest.raises(TensorPackFormatError, match="alignment") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the adjacent alignment mutation is rejected explicitly
        assert "alignment" in str(raised.value)

    def should_refuse_file_flags_when_unknown_bit_is_set(self) -> None:
        # Given: an honestly reauthenticated object with the first unknown file-flag bit set
        mutation = bytearray(_RETAINED_PATH.read_bytes())
        mutation[_FILE_FLAGS_OFFSET] = 1

        # When: the decoder validates the file flags
        with pytest.raises(TensorPackFormatError, match="flags") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the unknown file-level bit is rejected explicitly
        assert "flags" in str(raised.value)

    def should_refuse_record_flags_when_unknown_bit_is_set(self) -> None:
        # Given: an honestly reauthenticated object with the first unknown record-flag bit set
        mutation = bytearray(_RETAINED_PATH.read_bytes())
        mutation[_FIRST_RECORD_FLAGS_OFFSET] = 1

        # When: the decoder validates the first record header
        with pytest.raises(TensorPackFormatError, match="record flags") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the unknown record-level bit is rejected explicitly
        assert "record flags" in str(raised.value)

    def should_refuse_reserved_field_when_nonzero_bit_is_set(self) -> None:
        # Given: an honestly reauthenticated object with a nonzero record-reserved bit
        mutation = bytearray(_RETAINED_PATH.read_bytes())
        mutation[_FIRST_RECORD_RESERVED_OFFSET] = 1

        # When: the decoder validates the first record header
        with pytest.raises(TensorPackFormatError, match="reserved") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the reserved-field mutation is rejected explicitly
        assert "reserved" in str(raised.value)

    def should_refuse_crc_mismatch_when_payload_bit_is_changed(self) -> None:
        # Given: an honestly reauthenticated object with one changed payload bit
        mutation = bytearray(_RETAINED_PATH.read_bytes())
        mutation[_FIRST_PAYLOAD_OFFSET] ^= 1

        # When: the decoder validates the unchanged record CRC
        with pytest.raises(TensorPackFormatError, match="payload CRC") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: payload corruption is rejected by the record checksum
        assert "payload CRC" in str(raised.value)

    def should_refuse_nonzero_padding_when_alignment_byte_is_changed(self) -> None:
        # Given: an honestly reauthenticated object with one nonzero alignment byte
        mutation = bytearray(_RETAINED_PATH.read_bytes())
        mutation[_FIRST_PADDING_OFFSET] = 1

        # When: the decoder validates canonical zero padding
        with pytest.raises(TensorPackFormatError, match="padding is nonzero") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the noncanonical padding is rejected explicitly
        assert "padding is nonzero" in str(raised.value)

    def should_refuse_trailing_byte_when_declared_records_are_complete(self) -> None:
        # Given: an honestly reauthenticated object with one trailing byte
        mutation = _RETAINED_PATH.read_bytes() + b"\x00"

        # When: the decoder finishes the declared record inventory
        with pytest.raises(TensorPackFormatError, match="trailing") as raised:
            read_tensor_pack(mutation, _digest(mutation), wire_support.budget())

        # Then: the complete-file closure check rejects the extra byte
        assert "trailing" in str(raised.value)
