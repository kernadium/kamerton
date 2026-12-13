"""Given/When/Then coverage for python_jax's shared TensorPack hash operation."""

from __future__ import annotations

from io import BytesIO

import pytest
from kamerton_canonical.tensorpack import (
    hash_tensorpack_stream as shared_hash_tensorpack_stream,
)

from kamerton_jax import tensorpack
from kamerton_jax.tensorpack import (
    TensorPackFormatError,
    TensorPackResourceBudget,
    hash_tensor_pack,
)

_WIRE_KAT = bytes.fromhex(
    "6b616d6572746f6e5f74706b0000000001000000010000004000000000000000"
    "010005010000000003000000000000000300000000000000de0758cb00000000"
    "0300000000000000610000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0001ff"
)
_WIRE_KAT_SHA256 = "24ab18829dbc0cdfb3f34ccf135909da6063de79dcffa454bc6428fddfaf6c01"


def _budget(*, maximum_file_byte_count: int = 1 << 20) -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=maximum_file_byte_count,
        maximum_tensor_count=64,
        maximum_total_payload_byte_count=1 << 18,
    )


class WhenTheTensorPackHashFacadeIsObserved:
    def should_expose_the_exact_shared_streaming_leaf(self) -> None:
        # Given: the completed backend-free python_jax TensorPack facade

        # When: its hash callable and export surface are inspected
        exposed = tuple(tensorpack.__all__)

        # Then: python_jax directly reuses the sole shared Python-family implementation
        assert hash_tensor_pack is shared_hash_tensorpack_stream
        assert "hash_tensor_pack" in exposed


class WhenATensorPackStreamIsHashed:
    def should_return_the_known_digest_after_consuming_the_exact_extent(self) -> None:
        # Given: the frozen aligned TensorPack bytes and a permissive bounded budget
        source = BytesIO(_WIRE_KAT)

        # When: the shared streaming leaf hashes exactly the authenticated extent
        observed = hash_tensor_pack(
            source,
            expected_file_byte_count=len(_WIRE_KAT),
            resource_budget=_budget(),
        )

        # Then: the known digest publishes only after all bytes and EOF authenticate
        assert observed == _WIRE_KAT_SHA256
        assert source.tell() == len(_WIRE_KAT)

    @pytest.mark.parametrize(
        ("payload", "expected_file_byte_count", "budget", "message"),
        (
            pytest.param(
                _WIRE_KAT[:-1],
                len(_WIRE_KAT),
                _budget(),
                "truncated TensorPack file",
                id="truncated_extent",
            ),
            pytest.param(
                _WIRE_KAT,
                len(_WIRE_KAT) - 1,
                _budget(),
                "trailing bytes after authenticated file extent",
                id="undeclared_trailing_byte",
            ),
            pytest.param(
                _WIRE_KAT,
                len(_WIRE_KAT),
                _budget(maximum_file_byte_count=len(_WIRE_KAT) - 1),
                "file resource budget",
                id="file_budget",
            ),
        ),
    )
    def should_refuse_invalid_extent_or_budget_without_a_digest(
        self,
        payload: bytes,
        expected_file_byte_count: int,
        budget: TensorPackResourceBudget,
        message: str,
    ) -> None:
        # Given: bytes whose exact extent or resource envelope is invalid
        observed: str | None = None

        # When: the bounded shared hash operation consumes the stream
        with pytest.raises(TensorPackFormatError, match=message):
            observed = hash_tensor_pack(
                BytesIO(payload),
                expected_file_byte_count=expected_file_byte_count,
                resource_budget=budget,
            )

        # Then: no digest is returned from the refused operation
        assert observed is None
