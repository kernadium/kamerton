"""Given/When/Then coverage for python_jax's shared TensorPack read operation."""

from __future__ import annotations

import hashlib
from io import BytesIO
from typing import cast

import pytest
from kamerton_canonical.errors import CanonicalReferenceError as SharedCanonicalReferenceError
from kamerton_canonical.tensorpack import (
    TensorDType as SharedTensorDType,
)
from kamerton_canonical.tensorpack import (
    TensorPackFormatError as SharedTensorPackFormatError,
)
from kamerton_canonical.tensorpack import (
    TensorPackResourceBudget as SharedTensorPackResourceBudget,
)
from kamerton_canonical.tensorpack import (
    TensorRecord as SharedTensorRecord,
)
from kamerton_canonical.tensorpack import (
    read_tensorpack_stream as shared_read_tensorpack_stream,
)

from kamerton_jax import tensorpack
from kamerton_jax.tensorpack import (
    CanonicalReferenceError,
    TensorDType,
    TensorPackFormatError,
    TensorPackResourceBudget,
    TensorRecord,
    read_tensor_pack,
)

_WIRE_KAT = bytes.fromhex(
    "6b616d6572746f6e5f74706b0000000001000000010000004000000000000000"
    "010005010000000003000000000000000300000000000000de0758cb00000000"
    "0300000000000000610000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0001ff"
)
_WIRE_KAT_SHA256 = "24ab18829dbc0cdfb3f34ccf135909da6063de79dcffa454bc6428fddfaf6c01"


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


class WhenTheTensorPackFacadeIsObserved:
    def should_expose_the_shared_read_operation_when_the_facade_is_imported(self) -> None:
        # Given: the first backend-free python_jax TensorPack operation and its value/refusal types
        expected_names = (
            "CanonicalReferenceError",
            "TensorDType",
            "TensorPackFormatError",
            "TensorPackResourceBudget",
            "TensorPackStagedSink",
            "TensorPackWriteReceipt",
            "TensorRecord",
            "TensorRecordSource",
            "hash_tensor_pack",
            "read_tensor_pack",
            "write_tensor_pack",
        )

        # When: the python_jax TensorPack facade is inspected
        observed_names = tuple(tensorpack.__all__)

        # Then: every surface directly aliases the shared Python-family leaf
        assert observed_names == expected_names
        assert CanonicalReferenceError is SharedCanonicalReferenceError
        assert read_tensor_pack is shared_read_tensorpack_stream
        assert TensorDType is SharedTensorDType
        assert TensorPackFormatError is SharedTensorPackFormatError
        assert TensorPackResourceBudget is SharedTensorPackResourceBudget
        assert TensorRecord is SharedTensorRecord


class WhenATensorPackStreamIsRead:
    def should_publish_records_only_when_the_complete_identity_authenticates(self) -> None:
        # Given: the frozen aligned one-record TensorPack v1 known answer
        assert len(_WIRE_KAT) == 131
        assert hashlib.sha256(_WIRE_KAT).hexdigest() == _WIRE_KAT_SHA256

        # When: python_jax delegates the bounded authenticated read to the shared leaf
        observed = read_tensor_pack(
            BytesIO(_WIRE_KAT),
            expected_file_byte_count=len(_WIRE_KAT),
            expected_sha256=_WIRE_KAT_SHA256,
            resource_budget=_budget(),
        )

        # Then: one fresh immutable canonical record is published with exact payload bytes
        assert observed == (
            TensorRecord(
                name="a",
                dtype=TensorDType.UINT8,
                shape=(3,),
                payload=b"\x00\x01\xff",
            ),
        )

    @pytest.mark.parametrize(
        ("expected_file_byte_count", "expected_sha256", "budget", "message"),
        (
            pytest.param(
                130,
                _WIRE_KAT_SHA256,
                _budget(),
                "truncated tensor payload",
                id="short_extent",
            ),
            pytest.param(131, "0" * 64, _budget(), "SHA-256", id="wrong_identity"),
            pytest.param(
                131,
                _WIRE_KAT_SHA256,
                _budget(maximum_file_byte_count=130),
                "file resource budget",
                id="file_budget",
            ),
            pytest.param(
                131,
                _WIRE_KAT_SHA256,
                _budget(maximum_total_payload_byte_count=2),
                "total-payload resource budget",
                id="payload_budget",
            ),
        ),
    )
    def should_refuse_without_records_when_extent_identity_or_budget_is_invalid(
        self,
        expected_file_byte_count: int,
        expected_sha256: str,
        budget: TensorPackResourceBudget,
        message: str,
    ) -> None:
        # Given: valid frozen bytes paired with an invalid authenticated envelope

        # When: the complete stream is validated before any record can be returned
        with pytest.raises(TensorPackFormatError, match=message) as captured:
            read_tensor_pack(
                BytesIO(_WIRE_KAT),
                expected_file_byte_count=expected_file_byte_count,
                expected_sha256=expected_sha256,
                resource_budget=budget,
            )

        # Then: only the shared typed refusal escapes and no partial tuple exists
        assert type(captured.value) is SharedTensorPackFormatError

    def should_refuse_a_mutable_expected_identity_before_reading_the_stream(self) -> None:
        # Given: a valid stream and a mutable object in the exact SHA-256 slot
        source = BytesIO(_WIRE_KAT)

        # When: the shared reader authenticates the identity argument
        with pytest.raises(CanonicalReferenceError, match="lowercase 64-hex") as captured:
            read_tensor_pack(
                source,
                expected_file_byte_count=len(_WIRE_KAT),
                expected_sha256=cast(str, bytearray(_WIRE_KAT_SHA256.encode("ascii"))),
                resource_budget=_budget(),
            )

        # Then: invalid identity metadata is rejected before one source byte is consumed
        assert type(captured.value) is SharedCanonicalReferenceError
        assert source.tell() == 0
