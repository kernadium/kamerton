"""Frozen-asset tests for the backend-free scalar-conversion facade."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import cast

from kamerton_iree.data_type import (
    BFloat16Bits,
    Binary32Bits,
    DataTypeError,
    NonFiniteError,
    convert_scalar,
)

_ASSET_PATH = (
    Path(__file__).resolve().parents[5]
    / "spec"
    / "assets"
    / "conversion-kat"
    / "scalar-conversion-kat.v1.json"
)
_BINARY32_EXPONENT_MASK = 0x7F800000
_BFLOAT16_ROUND_MIDPOINT = 0x8000


def _asset() -> dict[str, object]:
    raw = _ASSET_PATH.read_bytes()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise AssertionError("scalar-conversion KAT root must be an object")
    return cast(dict[str, object], parsed)


def _binary32_to_bfloat16_bits(source_bits: int) -> int:
    exponent = source_bits & _BINARY32_EXPONENT_MASK
    fraction = source_bits & 0x007FFFFF
    if exponent == _BINARY32_EXPONENT_MASK and fraction:
        return ((source_bits >> 16) & 0x8000) | 0x7FC0
    upper = source_bits >> 16
    lower = source_bits & 0xFFFF
    if lower > _BFLOAT16_ROUND_MIDPOINT or (lower == _BFLOAT16_ROUND_MIDPOINT and upper & 1):
        upper += 1
    return upper & 0xFFFF


class TestScalarConversionFrozenRoutes(unittest.TestCase):
    def test_should_match_frozen_vectors_when_direct_routes_are_converted(self) -> None:
        # Given: the exact frozen asset and both admitted destination routes.
        document = _asset()
        routes = cast(dict[str, dict[str, object]], document["routes"])
        cases: tuple[tuple[str, Binary32Bits | BFloat16Bits, int, int], ...] = (
            ("fp64_to_fp32_direct_rne_v1", Binary32Bits(), 15, 0x7F800000),
            ("fp64_to_bf16_direct_rne_v1", BFloat16Bits(), 14, 0x7F80),
        )

        # When: every original frozen route/vector is converted.
        # Then: finite destinations match and overflow refuses.
        for route_id, route_tag, expected_count, exponent_mask in cases:
            route = routes[route_id]
            self.assertEqual(route["source_dtype"], "fp64")
            self.assertEqual(route["rounding"], "round_to_nearest_ties_to_even")
            self.assertEqual(route["intermediate_dtypes"], [])
            vectors = cast(list[dict[str, str]], route["vectors"])
            self.assertEqual(len(vectors), expected_count)
            for vector in vectors:
                source_bits = int(vector["source_bits"], 16)
                expected_bits = int(vector["expected_destination_bits"], 16)
                if expected_bits & exponent_mask == exponent_mask:
                    with self.assertRaises(NonFiniteError):
                        convert_scalar(source_bits, route_tag)
                else:
                    self.assertEqual(convert_scalar(source_bits, route_tag), expected_bits)

    def test_should_discriminate_double_rounding_when_frozen_witnesses_are_converted(self) -> None:
        # Given: all frozen witnesses whose fp32 intermediary changes the answer.
        document = _asset()
        negative_witnesses = cast(dict[str, list[dict[str, str]]], document["negative_witnesses"])
        witnesses = negative_witnesses["fp64_to_bf16_direct_rne_v1"]
        self.assertEqual(len(witnesses), 3)

        # When: direct bfloat16 and binary32-intermediate routes both execute.
        for witness in witnesses:
            source_bits = int(witness["source_bits"], 16)
            direct = convert_scalar(source_bits, BFloat16Bits())
            via_binary32 = _binary32_to_bfloat16_bits(convert_scalar(source_bits, Binary32Bits()))

            # Then: each route matches its frozen bits and remains distinct.
            self.assertEqual(direct, int(witness["direct_destination_bits"], 16))
            self.assertEqual(via_binary32, int(witness["via_fp32_destination_bits"], 16))
            self.assertNotEqual(direct, via_binary32)

    def test_should_refuse_invalid_scalar_conversion_when_foreign_callers_are_supplied(
        self,
    ) -> None:
        # Given: malformed source identities and original unrecognized routes.
        # When: each original caller attempts direct conversion.
        # Then: all malformed identities refuse under the exact original exception.
        for source in (True, -1, 1 << 64, 1.0, "3ff0000000000000", None):
            with self.assertRaises(DataTypeError):
                convert_scalar(source, Binary32Bits())  # type: ignore[arg-type]  # negative control: original malformed source identity
        for route in (object(), Binary32Bits, "fp32", None):
            with self.assertRaises(DataTypeError):
                convert_scalar(0x3FF0000000000000, route)  # type: ignore[arg-type]  # negative control: original foreign route tag

    def test_should_refuse_nonfinite_words_when_direct_routes_are_used(self) -> None:
        # Given: every original binary64 nonfinite encoding and both routes.
        # When: direct conversion is attempted.
        # Then: every exact original encoding refuses.
        for source_bits in (
            0x7FF0000000000000,
            0xFFF0000000000000,
            0x7FF8000000000001,
        ):
            for route in (Binary32Bits(), BFloat16Bits()):
                with self.assertRaises(NonFiniteError):
                    convert_scalar(source_bits, route)

    def test_should_refuse_finite_overflow_when_direct_routes_are_used(self) -> None:
        # Given: exact original finite words that round to infinity.
        # When: each original direct route is attempted.
        # Then: overflow refuses before a nonfinite destination is returned.
        overflow_cases = (
            (0x47EFFFFFF0000000, Binary32Bits()),
            (0x47EFF00000000000, BFloat16Bits()),
        )
        for source_bits, route in overflow_cases:
            with self.assertRaises(NonFiniteError):
                convert_scalar(source_bits, route)


if __name__ == "__main__":
    unittest.main()
