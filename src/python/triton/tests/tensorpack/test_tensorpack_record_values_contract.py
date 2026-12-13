"""Construction refusals of the immutable TensorPack values."""

from __future__ import annotations

import pytest

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import TensorPack, TensorPackErrorCode, TensorRecord
from tests.tensorpack.foundation_tensorpack_wire_test_support import capture_format_error

_RECORD = TensorRecord("value", ElementDataType.UINT8, (1,), b"x")


class WhenTensorRecordFieldsLeaveTheCanonicalDomain:
    @pytest.mark.parametrize(
        ("record_fields", "expected_message"),
        (
            pytest.param(
                (b"value", ElementDataType.UINT8, (1,), b"x"),
                "tensor name must be a string",
                id="name-as-bytes",
            ),
            pytest.param(
                ("välue", ElementDataType.UINT8, (1,), b"x"),
                "tensor name is not canonical ASCII",
                id="name-with-non-ascii-letter",
            ),
            pytest.param(
                ("value", "uint8", (1,), b"x"),
                "tensor element data type is not admitted",
                id="data-type-as-string",
            ),
            pytest.param(
                ("value", ElementDataType.UINT8, [1], b"x"),
                "tensor shape must be an immutable tuple",
                id="shape-as-list",
            ),
            pytest.param(
                ("value", ElementDataType.UINT8, (1,), bytearray(b"x")),
                "tensor payload must be immutable bytes",
                id="payload-as-bytearray",
            ),
            pytest.param(
                ("value", ElementDataType.UINT8, (1,) * 9, b"x"),
                "tensor rank must be in [0, 8]",
                id="rank-one-above-limit",
            ),
            pytest.param(
                ("value", ElementDataType.UINT8, (0,), b""),
                "non-scalar tensor dimensions must be positive",
                id="zero-dimension",
            ),
            pytest.param(
                ("value", ElementDataType.UINT8, (1 << 32, 1 << 32), b""),
                "tensor element count overflows unsigned-64",
                id="element-count-reaches-two-to-the-sixty-four",
            ),
            pytest.param(
                ("value", ElementDataType.FP32, (1 << 62,), b""),
                "tensor payload byte count overflows unsigned-64",
                id="fp32-payload-bytes-overflow-unsigned-64",
            ),
            pytest.param(
                ("value", ElementDataType.UINT8, (2,), b"x"),
                "tensor payload size does not match dtype and shape",
                id="payload-one-byte-short",
            ),
        ),
    )
    def should_refuse_construction_with_the_reason_of_that_field(
        self,
        record_fields: tuple[str, ElementDataType, tuple[int, ...], bytes],
        expected_message: str,
    ) -> None:
        # Given: record fields whose only defect is the one field named by the row
        name, element_data_type, shape, payload = record_fields

        # When: an immutable tensor record is constructed from them
        error = capture_format_error(
            lambda: TensorRecord(name, element_data_type, shape, payload),
        )

        # Then: construction refuses with the format code and that field's reason
        assert error.code is TensorPackErrorCode.INVALID_FORMAT
        assert str(error) == expected_message


class WhenTensorPackRecordsAreNotAnExactTupleOfRecords:
    @pytest.mark.parametrize(
        ("records", "expected_message"),
        (
            pytest.param(
                [_RECORD],
                "TensorPack records must be an immutable tuple",
                id="records-as-list",
            ),
            pytest.param(
                (_RECORD, "zeta"),
                "TensorPack records must contain only tensor records",
                id="tuple-holding-a-string",
            ),
        ),
    )
    def should_refuse_construction_of_the_pack(
        self,
        records: tuple[TensorRecord, ...],
        expected_message: str,
    ) -> None:
        # Given: a record collection that is not an exact tuple of tensor records
        supplied = records

        # When: a pack is constructed from it
        error = capture_format_error(lambda: TensorPack(supplied))

        # Then: construction refuses with the format code and the collection's reason
        assert error.code is TensorPackErrorCode.INVALID_FORMAT
        assert str(error) == expected_message


class WhenARequestedTensorIsAbsentFromAPack:
    def should_refuse_with_the_requested_tensor_missing_identity(self) -> None:
        # Given: a canonical pack holding alpha and gamma but not beta, which sorts between them
        pack = TensorPack(
            (
                TensorRecord("alpha", ElementDataType.UINT8, (1,), b"x"),
                TensorRecord("gamma", ElementDataType.UINT8, (1,), b"y"),
            )
        )

        # When: beta is looked up by name
        error = capture_format_error(lambda: pack.find("beta"))

        # Then: the lookup refuses with the stable missing-tensor identity
        assert error.code is TensorPackErrorCode.REQUESTED_TENSOR_MISSING
        assert str(error) == "TensorPack does not contain the requested tensor"
