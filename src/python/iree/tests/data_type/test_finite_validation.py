"""Focused exact-bit tests for the backend-free finite-validation facade."""

from __future__ import annotations

import unittest
from collections.abc import Callable

from kamerton_iree.data_type import (
    BFloat16Bits,
    Binary32Bits,
    Binary64Bits,
    DataTypeError,
    NonFiniteError,
    validate_finite,
)


class TestFiniteValidation(unittest.TestCase):
    def test_should_preserve_finite_encodings_when_all_storage_routes_are_validated(self) -> None:
        # Given: zero, subnormal, normal, and maximum-finite encodings per route.
        cases = (
            (Binary64Bits(), (0, 1, 0x3FF0000000000000, 0x7FEFFFFFFFFFFFFF)),
            (Binary32Bits(), (0, 1, 0x3F800000, 0x7F7FFFFF)),
            (BFloat16Bits(), (0, 1, 0x3F80, 0x7F7F)),
        )
        # Observe the actual void-return facade through an object-return callable type,
        # without a wrapper, replacement operation or type suppression.
        operation: Callable[[int, Binary64Bits | Binary32Bits | BFloat16Bits], object] = (
            validate_finite
        )

        # When: the existing bit facade validates each native storage encoding.
        # Then: validation preserves every encoding with the native zero-value return.
        for route, finite_encodings in cases:
            for bits in finite_encodings:
                self.assertIsNone(operation(bits, route))

    def test_should_refuse_each_nonfinite_family_when_storage_routes_are_validated(self) -> None:
        # Given: positive infinity, negative infinity, and NaN in every format.
        cases = (
            (
                Binary64Bits(),
                (0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000001),
            ),
            (Binary32Bits(), (0x7F800000, 0xFF800000, 0x7FC00001)),
            (BFloat16Bits(), (0x7F80, 0xFF80, 0x7FC1)),
        )

        # When: the existing strict facade examines every exponent-all-ones value.
        # Then: positive/negative infinity and NaN receive exact strict refusal.
        for route, nonfinite_encodings in cases:
            for bits in nonfinite_encodings:
                with self.assertRaises(NonFiniteError):
                    validate_finite(bits, route)

    def test_should_refuse_malformed_widths_when_exact_bit_routes_are_validated(self) -> None:
        # Given: the original adjacent non-integer/overflow exact-width caller values.
        malformed_cases = (
            (True, Binary64Bits()),
            (-1, Binary64Bits()),
            (1 << 64, Binary64Bits()),
            (1 << 32, Binary32Bits()),
            (1 << 16, BFloat16Bits()),
            (1.0, Binary32Bits()),
            ("3f80", BFloat16Bits()),
        )
        # When: the existing exact-bit facade sees each malformed width.
        # Then: typed refusal admits no malformed scalar.
        for bits, route in malformed_cases:
            with self.assertRaises(DataTypeError):
                validate_finite(bits, route)  # type: ignore[arg-type]  # negative control: malformed bit width

    def test_should_refuse_route_substitution_when_strong_tags_are_not_instantiated(self) -> None:
        # Given: the original foreign, type, string and absent scalar route values.
        # When: the exact-bit facade receives those non-instantiated strong tags.
        # Then: typed refusal admits no substitute route.
        for route in (object(), Binary64Bits, Binary32Bits, BFloat16Bits, "fp32", None):
            with self.assertRaises(DataTypeError):
                validate_finite(0, route)  # type: ignore[arg-type]  # negative control: uninstantiated route tag


if __name__ == "__main__":
    unittest.main()
