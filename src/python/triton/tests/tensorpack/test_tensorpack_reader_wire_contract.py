"""Strict-reader refusals for single malformed TensorPack v1 wire fields.

Every refused file is honestly authenticated (its SHA-256 is recomputed), so each refusal comes
from structural validation of exactly one crafted field, never from the identity check.
"""

from __future__ import annotations

import pytest

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import (
    TensorPackErrorCode,
    TensorRecord,
    encode,
    read_tensor_pack,
)
from tests.tensorpack.foundation_tensorpack_wire_test_support import (
    FP32_CODE,
    UNSIGNED_64_MAXIMUM,
    WireRecord,
    budget,
    capture_format_error,
    sha256_hex,
    wire_pack,
)

_FP32_PAYLOAD = bytes(range(24))


class WhenTheIndependentWireLayoutIsComparedWithTheEncoder:
    def should_equal_the_encoder_bytes_when_records_are_laid_out_in_canonical_order(self) -> None:
        # Given: an fp32 rank-two record and a uint8 rank-one record supplied out of order
        records = (
            TensorRecord("beta", ElementDataType.UINT8, (1,), b"x"),
            TensorRecord("alpha", ElementDataType.FP32, (2, 3), _FP32_PAYLOAD),
        )

        # When: production encodes them under an ample caller budget
        encoded = encode(records, budget())

        # Then: the bytes equal the independent field-order layout with 64-byte payload padding
        assert encoded == wire_pack(
            WireRecord(b"alpha", (2, 3), _FP32_PAYLOAD, dtype_code=FP32_CODE),
            WireRecord(b"beta", (1,), b"x"),
        )


class WhenOneWireFieldOfAnAuthenticatedPackIsMalformed:
    @pytest.mark.parametrize(
        ("crafted", "expected_code", "expected_message"),
        (
            pytest.param(
                wire_pack()[:12] + b"\x01" + wire_pack()[13:],
                TensorPackErrorCode.INVALID_FORMAT,
                "noncanonical TensorPack magic, version, alignment, or flags",
                id="magic-padding-0",
            ),
            pytest.param(
                wire_pack()[:13] + b"\x01" + wire_pack()[14:],
                TensorPackErrorCode.INVALID_FORMAT,
                "noncanonical TensorPack magic, version, alignment, or flags",
                id="magic-padding-1",
            ),
            pytest.param(
                wire_pack()[:14] + b"\x01" + wire_pack()[15:],
                TensorPackErrorCode.INVALID_FORMAT,
                "noncanonical TensorPack magic, version, alignment, or flags",
                id="magic-padding-2",
            ),
            pytest.param(
                wire_pack()[:15] + b"\x01" + wire_pack()[16:],
                TensorPackErrorCode.INVALID_FORMAT,
                "noncanonical TensorPack magic, version, alignment, or flags",
                id="magic-padding-3",
            ),
            pytest.param(
                wire_pack(tensor_count=1),
                TensorPackErrorCode.INVALID_FORMAT,
                "truncated tensor record header",
                id="declared-count-exceeds-file-capacity",
            ),
            pytest.param(
                wire_pack(WireRecord(b"", (1,), b"x")),
                TensorPackErrorCode.INVALID_FORMAT,
                "invalid name count or rank",
                id="name-size-zero",
            ),
            pytest.param(
                wire_pack(WireRecord(b"value", (1,), b"x", declared_name_bytes=513)),
                TensorPackErrorCode.INVALID_FORMAT,
                "invalid name count or rank",
                id="name-size-one-above-limit",
            ),
            pytest.param(
                wire_pack(WireRecord(b"value", (1,), b"x", declared_rank=9)),
                TensorPackErrorCode.INVALID_FORMAT,
                "invalid name count or rank",
                id="rank-one-above-limit",
            ),
            pytest.param(
                wire_pack(WireRecord(b"value", (0,), b"")),
                TensorPackErrorCode.INVALID_FORMAT,
                "every non-scalar dimension must be an unsigned nonzero u64",
                id="zero-dimension",
            ),
            pytest.param(
                wire_pack(
                    WireRecord(b"value", (1 << 32, 1 << 32), b"", declared_element_count=0),
                ),
                TensorPackErrorCode.INVALID_FORMAT,
                "shape element count overflows u64",
                id="dimension-product-reaches-two-to-the-sixty-four",
            ),
            pytest.param(
                wire_pack(WireRecord(b"value", (2,), b"xy", declared_element_count=1)),
                TensorPackErrorCode.INVALID_FORMAT,
                "element or payload byte count does not match shape/dtype",
                id="element-count-one-below-shape",
            ),
            pytest.param(
                wire_pack(WireRecord(b"value", (2,), b"xy", declared_payload_bytes=3)),
                TensorPackErrorCode.INVALID_FORMAT,
                "element or payload byte count does not match shape/dtype",
                id="payload-bytes-one-above-shape",
            ),
            pytest.param(
                wire_pack(
                    WireRecord(
                        b"value",
                        (1 << 62,),
                        b"",
                        dtype_code=FP32_CODE,
                        declared_payload_bytes=0,
                    ),
                ),
                TensorPackErrorCode.INVALID_FORMAT,
                "element or payload byte count does not match shape/dtype",
                id="fp32-payload-bytes-overflow-unsigned-64",
            ),
            pytest.param(
                wire_pack(WireRecord(b"Value", (1,), b"x")),
                TensorPackErrorCode.INVALID_FORMAT,
                "tensor name grammar or ascending order is invalid",
                id="name-with-uppercase-letter",
            ),
            pytest.param(
                wire_pack(WireRecord(b"1value", (1,), b"x")),
                TensorPackErrorCode.INVALID_FORMAT,
                "tensor name grammar or ascending order is invalid",
                id="name-with-leading-digit",
            ),
            pytest.param(
                wire_pack(WireRecord(b"value.", (1,), b"x")),
                TensorPackErrorCode.INVALID_FORMAT,
                "tensor name grammar or ascending order is invalid",
                id="name-with-trailing-separator",
            ),
            pytest.param(
                wire_pack(WireRecord(b"beta", (1,), b"x"), WireRecord(b"alpha", (1,), b"y")),
                TensorPackErrorCode.INVALID_FORMAT,
                "tensor name grammar or ascending order is invalid",
                id="descending-names",
            ),
            pytest.param(
                wire_pack(WireRecord(b"alpha", (1,), b"x"), WireRecord(b"alpha", (1,), b"y")),
                TensorPackErrorCode.INVALID_FORMAT,
                "tensor name grammar or ascending order is invalid",
                id="duplicate-names",
            ),
            pytest.param(
                wire_pack(
                    WireRecord(b"alpha", (1,), b"x"),
                    WireRecord(
                        b"beta",
                        (UNSIGNED_64_MAXIMUM,),
                        b"",
                        declared_payload_bytes=UNSIGNED_64_MAXIMUM,
                    ),
                ),
                TensorPackErrorCode.PAYLOAD_RESOURCE_BUDGET_EXCEEDED,
                "total payload byte count overflows u64",
                id="total-payload-bytes-overflow-unsigned-64",
            ),
        ),
    )
    def should_refuse_the_complete_file_with_the_stable_reason_of_that_field(
        self,
        crafted: bytes,
        expected_code: TensorPackErrorCode,
        expected_message: str,
    ) -> None:
        # Given: an honestly authenticated file whose only defect is one crafted wire field
        identity = sha256_hex(crafted)

        # When: the strict reader validates the complete file under an ample budget
        error = capture_format_error(lambda: read_tensor_pack(crafted, identity, budget()))

        # Then: the refusal carries the stable code and the reason that names that field
        assert error.code is expected_code
        assert str(error) == expected_message
