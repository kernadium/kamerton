"""Wire known answers and strict-admission controls for TensorPack v1."""

import hashlib
import struct
from collections.abc import Callable
from typing import cast

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackFormatError,
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
    read_tensorpack_record,
    tensorpack_sha256,
)

# Contract KAT: one uint8 vector has a 32-byte header and payload at absolute offset 128.
_WIRE_KAT = bytes.fromhex(
    "6b616d6572746f6e5f74706b0000000001000000010000004000000000000000"
    "010005010000000003000000000000000300000000000000de0758cb00000000"
    "0300000000000000610000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0001ff"
)
_WIRE_KAT_SHA256 = "24ab18829dbc0cdfb3f34ccf135909da6063de79dcffa454bc6428fddfaf6c01"
_EMPTY_WIRE_KAT = bytes.fromhex("6b616d6572746f6e5f74706b0000000001000000000000004000000000000000")


def _budget(
    *,
    maximum_file_byte_count: int = 1 << 20,
    maximum_tensor_count: int = 64,
    maximum_total_payload_byte_count: int = 1 << 18,
) -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=maximum_file_byte_count,
        maximum_tensor_count=maximum_tensor_count,
        maximum_total_payload_byte_count=maximum_total_payload_byte_count,
    )


def _decode_current(
    tensorpack_bytes: bytes,
    resource_budget: TensorPackResourceBudget | None = None,
) -> tuple[TensorRecord, ...]:
    expected_sha256 = hashlib.sha256(tensorpack_bytes).hexdigest()
    return decode_tensorpack(
        tensorpack_bytes,
        expected_sha256=expected_sha256,
        resource_budget=resource_budget or _budget(),
    )


def _record(
    name: str = "a",
    dtype: TensorDType = TensorDType.UINT8,
    shape: tuple[int, ...] = (3,),
    payload: bytes = b"\x00\x01\xff",
) -> TensorRecord:
    return TensorRecord(name=name, dtype=dtype, shape=shape, payload=payload)


class WhenTheKnownTensorIsEncoded:
    def should_match_the_frozen_wire_bytes_and_roundtrip(self) -> None:
        # Given: the independently derived one-tensor v1 known answer
        record = _record()
        # When: the canonical writer, digest helper, and strict reader process it
        encoded = encode_tensorpack((record,))
        decoded = decode_tensorpack(
            encoded,
            expected_sha256=_WIRE_KAT_SHA256,
            resource_budget=_budget(),
        )
        # Then: exact bytes, SHA-256, alignment, and logical content agree
        assert encoded == _WIRE_KAT
        assert tensorpack_sha256(encoded) == _WIRE_KAT_SHA256
        assert encoded[73:128] == bytes(55)
        assert decoded == (record,)
        assert encode_tensorpack(()) == _EMPTY_WIRE_KAT
        assert _decode_current(_EMPTY_WIRE_KAT) == ()

    def should_emit_the_frozen_crc32_iso_hdlc_check_value(self) -> None:
        # Given: one payload contains the standard ASCII CRC check sequence
        record = _record(shape=(9,), payload=b"123456789")

        # When: the canonical writer emits its payload checksum field
        encoded = encode_tensorpack((record,))

        # Then: the literal CRC-32/ISO-HDLC known answer occupies the record field
        expected_crc = 0xCBF4_3926
        assert struct.unpack_from("<I", encoded, 56)[0] == expected_crc


class WhenEveryFrozenDtypeIsEncoded:
    @pytest.mark.parametrize(
        ("dtype", "expected_code", "expected_byte_count"),
        (
            pytest.param(TensorDType.FP32, 1, 4, id="fp32"),
            pytest.param(TensorDType.FP64, 2, 8, id="fp64"),
            pytest.param(TensorDType.FP16, 3, 2, id="fp16"),
            pytest.param(TensorDType.BF16, 4, 2, id="bf16"),
            pytest.param(TensorDType.UINT8, 5, 1, id="uint8"),
            pytest.param(TensorDType.INT8, 6, 1, id="int8"),
            pytest.param(TensorDType.UINT32, 7, 4, id="uint32"),
            pytest.param(TensorDType.UINT64, 8, 8, id="uint64"),
        ),
    )
    def should_emit_its_exact_code_and_width(
        self,
        dtype: TensorDType,
        expected_code: int,
        expected_byte_count: int,
    ) -> None:
        # Given: two elements represented by one frozen dtype-table row
        payload = bytes(expected_byte_count * 2)
        record = _record(dtype=dtype, shape=(2,), payload=payload)

        # When: the record is encoded and decoded
        encoded = encode_tensorpack((record,))
        decoded = _decode_current(encoded)

        # Then: the wire code, payload byte count, and immutable dtype survive exactly
        assert encoded[34] == expected_code
        assert struct.unpack_from("<Q", encoded, 48)[0] == expected_byte_count * 2
        assert decoded == (record,)


class WhenScalarAndUnsortedRecordsAreEncoded:
    def should_encode_a_scalar_with_element_count_one(self) -> None:
        # Given: one rank-zero fp64 scalar payload
        scalar = _record(dtype=TensorDType.FP64, shape=(), payload=bytes(8))

        # When: the scalar is encoded and decoded
        encoded = encode_tensorpack((scalar,))
        decoded = _decode_current(encoded)

        # Then: rank and element count use the frozen scalar convention
        assert encoded[35] == 0
        assert struct.unpack_from("<Q", encoded, 40)[0] == 1
        assert decoded == (scalar,)

    def should_sort_by_unsigned_utf8_name_bytes(self) -> None:
        # Given: two records arrive in reverse canonical name order
        later = _record(name="blocks.1", shape=(1,), payload=b"\x01")
        earlier = _record(name="blocks.0", shape=(1,), payload=b"\x00")

        # When: the writer emits and the strict reader decodes them
        decoded = _decode_current(encode_tensorpack((later, earlier)))

        # Then: the sole canonical representation is strictly ascending
        assert tuple(record.name for record in decoded) == ("blocks.0", "blocks.1")


class WhenAWriterInputIsNoncanonical:
    @pytest.mark.parametrize(
        "name",
        (
            pytest.param("", id="empty"),
            pytest.param("A", id="uppercase"),
            pytest.param("a..b", id="empty-segment"),
            pytest.param("é", id="non-ascii"),
            pytest.param("\ud800", id="unpaired-surrogate"),
            pytest.param("a" * 513, id="over-512-bytes"),
            pytest.param(cast(str, 7), id="non-string"),
        ),
    )
    def should_refuse_an_invalid_tensor_name(self, name: str) -> None:
        # Given: a tensor name outside the exact UTF-8 byte bound or grammar

        # When: immutable record construction validates it
        # Then: writer-side configuration is refused before encoding
        with pytest.raises(CanonicalReferenceError, match="tensor name"):
            _record(name=name)

    @pytest.mark.parametrize(
        ("shape", "payload"),
        (
            pytest.param((0,), b"", id="zero-dimension"),
            pytest.param((True,), b"\x00", id="boolean-dimension"),
            pytest.param((1,) * 9, b"\x00", id="rank-nine"),
            pytest.param((2,), b"\x00", id="wrong-payload-count"),
        ),
    )
    def should_refuse_an_invalid_shape_or_payload(
        self, shape: tuple[int, ...], payload: bytes
    ) -> None:
        # Given: a noncanonical dimension list, rank, or payload length

        # When: immutable record construction validates it
        # Then: writer-side configuration is refused before encoding
        with pytest.raises(CanonicalReferenceError):
            _record(shape=shape, payload=payload)

    @pytest.mark.parametrize(
        ("records", "message"),
        (
            pytest.param(
                (_record(shape=(1,), payload=b"\x00"), _record(shape=(1,), payload=b"\x01")),
                "duplicate",
                id="duplicate-name",
            ),
            pytest.param((cast(TensorRecord, "invalid"),), "canonical", id="wrong-record-type"),
        ),
    )
    def should_refuse_a_noncanonical_record_collection(
        self, records: tuple[TensorRecord, ...], message: str
    ) -> None:
        # Given: a collection has duplicate names or a value outside TensorRecord

        # When: the canonical writer validates the complete collection
        # Then: it refuses rather than sorting or overwriting invalid values
        with pytest.raises(CanonicalReferenceError, match=message):
            encode_tensorpack(records)


class WhenAuthenticatedBytesMutateWithinAField:
    @pytest.mark.parametrize(
        ("offset", "replacement"),
        (
            pytest.param(0, b"X", id="magic"),
            pytest.param(12, b"\x01", id="magic-padding-0"),
            pytest.param(13, b"\x01", id="magic-padding-1"),
            pytest.param(14, b"\x01", id="magic-padding-2"),
            pytest.param(15, b"\x01", id="magic-padding-3"),
            pytest.param(16, b"\x02\x00", id="major-version"),
            pytest.param(18, b"\x01\x00", id="minor-version"),
            pytest.param(20, b"\x00\x00\x00\x00", id="zero-declared-tensors"),
            pytest.param(20, b"\x02\x00\x00\x00", id="two-declared-tensors"),
            pytest.param(24, b"\x20\x00\x00\x00", id="alignment"),
            pytest.param(28, b"\x01\x00\x00\x00", id="file-flags"),
            pytest.param(32, b"\x00\x00", id="empty-name"),
            pytest.param(32, b"\x01\x02", id="over-512-byte-name"),
            pytest.param(34, b"\x09", id="dtype"),
            pytest.param(35, b"\x09", id="rank"),
            pytest.param(36, b"\x01\x00\x00\x00", id="record-flags"),
            pytest.param(40, b"\x04\x00\x00\x00\x00\x00\x00\x00", id="element-count"),
            pytest.param(48, b"\x04\x00\x00\x00\x00\x00\x00\x00", id="payload-count"),
            pytest.param(56, b"\x00\x00\x00\x00", id="payload-crc"),
            pytest.param(60, b"\x01\x00\x00\x00", id="reserved"),
            pytest.param(64, b"\x00\x00\x00\x00\x00\x00\x00\x00", id="zero-dimension"),
            pytest.param(72, b"A", id="name-grammar"),
            pytest.param(72, b"\xff", id="name-utf8"),
            pytest.param(73, b"\x01", id="padding"),
            pytest.param(128, b"\x01", id="payload"),
        ),
    )
    def should_refuse_the_noncanonical_record(self, offset: int, replacement: bytes) -> None:
        # Given: one field changes and the external digest authenticates those changed bytes
        mutated = bytearray(_WIRE_KAT)
        mutated[offset : offset + len(replacement)] = replacement

        # When: the strict reader validates the authenticated mutation
        # Then: the corresponding format violation is rejected
        with pytest.raises(TensorPackFormatError):
            _decode_current(bytes(mutated))

    def should_refuse_checked_payload_arithmetic_overflow(self) -> None:
        # Given: an authenticated uint64 record declares a maximum dimension and element count
        mutated = bytearray(_WIRE_KAT)
        mutated[34] = TensorDType.UINT64.code
        struct.pack_into("<Q", mutated, 40, (1 << 64) - 1)
        struct.pack_into("<Q", mutated, 64, (1 << 64) - 1)

        # When: the reader derives payload bytes using checked u64 arithmetic
        # Then: multiplication overflow is rejected before payload admission
        with pytest.raises(TensorPackFormatError):
            _decode_current(bytes(mutated))

    def should_refuse_checked_shape_product_overflow(self) -> None:
        # Given: a rank-two record declares dimensions MAX_U64 and two before its moved name
        mutated = bytearray(_WIRE_KAT)
        mutated[35] = 2
        struct.pack_into("<Q", mutated, 64, (1 << 64) - 1)
        struct.pack_into("<Q", mutated, 72, 2)
        mutated[80] = ord("a")

        # When: the reader derives the element count with checked u64 arithmetic
        # Then: shape-product overflow is rejected before payload admission
        with pytest.raises(TensorPackFormatError, match="element count overflows"):
            _decode_current(bytes(mutated))


class WhenAuthenticatedFileStructureIsInvalid:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param(lambda value: value[:20], id="truncated-header"),
            pytest.param(lambda value: value[:-1], id="truncated-payload"),
            pytest.param(lambda value: value + b"\x00", id="trailing-byte"),
            pytest.param(lambda _value: _EMPTY_WIRE_KAT + b"\x00", id="trailing-after-empty"),
        ),
    )
    def should_refuse_truncation_or_trailing_bytes(
        self, mutation: Callable[[bytes], bytes]
    ) -> None:
        # Given: a whole-file structural mutation has its own matching external digest
        mutated = mutation(_WIRE_KAT)

        # When: the strict reader consumes the declared records
        # Then: truncation and trailing bytes are rejected
        with pytest.raises(TensorPackFormatError):
            _decode_current(mutated)

    def should_refuse_a_complete_file_digest_mismatch(self) -> None:
        # Given: valid TensorPack bytes are paired with a different authenticated digest

        # When: complete-file authentication runs after bounded parsing and CRC validation
        # Then: the mismatch is a persisted-format failure
        with pytest.raises(TensorPackFormatError, match="SHA-256"):
            decode_tensorpack(
                _WIRE_KAT,
                expected_sha256="0" * 64,
                resource_budget=_budget(),
            )

    def should_refuse_a_nonlowercase_expected_digest(self) -> None:
        # Given: the expected digest uses an uppercase representation

        # When: the reader validates its external authentication input
        # Then: it refuses the representation before parsing
        with pytest.raises(CanonicalReferenceError, match="lowercase"):
            decode_tensorpack(
                _WIRE_KAT,
                expected_sha256=_WIRE_KAT_SHA256.upper(),
                resource_budget=_budget(),
            )


class WhenCanonicalNameOrderIsCorrupted:
    @pytest.mark.parametrize(
        ("offset", "replacement"),
        (
            pytest.param(72, b"z", id="descending"),
            pytest.param(169, b"a", id="duplicate"),
        ),
    )
    def should_refuse_unsorted_or_duplicate_names(self, offset: int, replacement: bytes) -> None:
        # Given: a valid two-record pack is changed into descending or duplicate name order
        first = _record(name="a", shape=(1,), payload=b"\x00")
        second = _record(name="b", shape=(1,), payload=b"\x01")
        mutated = bytearray(encode_tensorpack((first, second)))
        mutated[offset : offset + 1] = replacement

        # When: the authenticated file is decoded
        # Then: strict unsigned-UTF-8 order and uniqueness are enforced
        with pytest.raises(TensorPackFormatError, match="ascending"):
            _decode_current(bytes(mutated))


class WhenAResourceBudgetIsTooSmall:
    @pytest.mark.parametrize(
        "resource_budget",
        (
            pytest.param(_budget(maximum_file_byte_count=130), id="file-bytes"),
            pytest.param(_budget(maximum_tensor_count=0), id="tensor-count"),
            pytest.param(_budget(maximum_total_payload_byte_count=2), id="payload-bytes"),
        ),
    )
    def should_refuse_before_admitting_the_excess(
        self, resource_budget: TensorPackResourceBudget
    ) -> None:
        # Given: one caller-supplied limit excludes the otherwise valid known answer

        # When: the authenticated reader applies the explicit budget
        # Then: excess work or payload is a format-admission failure
        with pytest.raises(TensorPackFormatError, match="resource budget"):
            decode_tensorpack(
                _WIRE_KAT,
                expected_sha256=_WIRE_KAT_SHA256,
                resource_budget=resource_budget,
            )

    def should_refuse_an_invalid_budget_configuration(self) -> None:
        # Given: a caller supplies a negative resource limit

        # When: immutable budget construction validates fixed-width bounds
        # Then: the invalid reader configuration is refused
        with pytest.raises(CanonicalReferenceError, match="resource budget"):
            _budget(maximum_file_byte_count=-1)


class WhenOneNamedRecordIsRead:
    def should_return_only_the_requested_record_after_full_validation(self) -> None:
        # Given: a valid pack contains two independent payloads
        requested = _record(name="a", shape=(1,), payload=b"\x00")
        other = _record(name="b", shape=(1,), payload=b"\x01")
        encoded = encode_tensorpack((requested, other))

        # When: the authenticated named reader selects the first record
        observed = read_tensorpack_record(
            encoded,
            "a",
            expected_sha256=tensorpack_sha256(encoded),
            resource_budget=_budget(),
        )

        # Then: it returns exactly the requested immutable payload
        assert observed == requested

    def should_reject_corruption_in_an_unrequested_payload(self) -> None:
        # Given: the second payload is corrupt but the external digest authenticates the mutation
        requested = _record(name="a", shape=(1,), payload=b"\x00")
        other = _record(name="b", shape=(1,), payload=b"\x01")
        mutated = bytearray(encode_tensorpack((requested, other)))
        mutated[-1] ^= 1
        changed = bytes(mutated)

        # When: a named read asks only for the first payload
        # Then: complete-file validation still rejects the unrelated CRC failure
        with pytest.raises(TensorPackFormatError, match="CRC"):
            read_tensorpack_record(
                changed,
                "a",
                expected_sha256=tensorpack_sha256(changed),
                resource_budget=_budget(),
            )

    def should_report_an_absent_canonical_name(self) -> None:
        # Given: an authenticated pack has no record with the requested canonical name
        encoded = encode_tensorpack((_record(),))

        # When: the reader validates the complete pack and resolves the name
        # Then: absence is distinct from byte corruption
        with pytest.raises(KeyError, match="absent"):
            read_tensorpack_record(
                encoded,
                "missing",
                expected_sha256=tensorpack_sha256(encoded),
                resource_budget=_budget(),
            )


class WhenImmutableApiValuesAreMisTyped:
    def should_refuse_mutable_bytes_in_the_digest_helper(self) -> None:
        # Given: mutable bytes are presented to the complete-file digest helper
        tensorpack_bytes = cast(bytes, bytearray(_WIRE_KAT))

        # When: the helper validates its ownership boundary
        # Then: it refuses rather than hashing mutable storage
        with pytest.raises(TypeError, match="immutable bytes"):
            tensorpack_sha256(tensorpack_bytes)
