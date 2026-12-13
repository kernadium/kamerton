"""Given/When/Then coverage for python_jax scalar finite validation."""

from __future__ import annotations

import struct
from typing import cast

import pytest

from kamerton_jax.data_type import DataTypeError, DataTypeErrorCode, validate_finite


def _binary64_from_bits(bits: int) -> float:
    return cast(float, struct.unpack("<d", struct.pack("<Q", bits))[0])


class WhenFiniteScalarValidationExecutes:
    def should_preserve_finite_bits_and_refuse_nonfinite_values(self) -> None:
        # Given: finite subnormal/negative-zero values and two nonfinite binary64 values
        finite = (_binary64_from_bits(1), _binary64_from_bits(0x8000_0000_0000_0000))
        nonfinite = (float("inf"), float("nan"))

        # When: each exact binary64 scalar is validated without canonicalization
        for value in finite:
            validate_finite(value)
        failures = []
        for value in nonfinite:
            with pytest.raises(DataTypeError) as captured:
                validate_finite(value)
            failures.append(captured.value)

        # Then: finite payloads are unchanged and every nonfinite value is strictly refused
        assert tuple(struct.pack("<d", value) for value in finite) == (
            b"\x01\x00\x00\x00\x00\x00\x00\x00",
            b"\x00\x00\x00\x00\x00\x00\x00\x80",
        )
        assert all(error.code is DataTypeErrorCode.NONFINITE for error in failures)
