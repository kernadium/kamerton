"""Focused layout, exact-bit, ownership, and refusal tests for convert_tensor."""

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
    NormalizedLayoutTransform,
    TensorConversionRoute,
    TensorView,
    TensorViewClass,
    TensorViewDescriptor,
    convert_tensor,
)

_ASSET_PATH = (
    Path(__file__).resolve().parents[5]
    / "spec"
    / "assets"
    / "conversion-kat"
    / "scalar-conversion-kat.v1.json"
)


def _view(
    storage: tuple[int, ...],
    dimensions: tuple[int, ...],
    layout: tuple[tuple[int, ...], int, tuple[int, ...], NormalizedLayoutTransform],
) -> TensorView:
    strides, offset, axis_order, transform = layout
    return TensorView(
        storage,
        TensorViewDescriptor(
            rank=len(dimensions),
            shape_dimensions=dimensions,
            strides_elements=strides,
            storage_offset_elements=offset,
            storage_extent_elements=len(storage),
            storage_identity=id(storage),
            axis_order=axis_order,
            transform=transform,
            element_dtype="fp64",
        ),
    )


def _layout_views() -> tuple[tuple[TensorView, TensorViewClass], ...]:
    values = (
        0x3FF0000000000000,
        0x4000000000000000,
        0x4008000000000000,
        0x4010000000000000,
    )
    offset_storage = (0xBFF0000000000000, *values)
    transposed_storage = (values[0], values[2], values[1], values[3])
    strided_storage = (
        values[0],
        0,
        values[1],
        0,
        values[2],
        0,
        values[3],
    )
    return (
        (
            TensorView.canonical(values, (2, 2), "fp64"),
            TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
        ),
        (
            _view(
                offset_storage,
                (4,),
                ((1,), 1, (0,), NormalizedLayoutTransform.identity(1)),
            ),
            TensorViewClass.OFFSET_CONTIGUOUS,
        ),
        (
            _view(
                transposed_storage,
                (2, 2),
                (
                    (1, 2),
                    0,
                    (1, 0),
                    NormalizedLayoutTransform((1, 0), (1, 1)),
                ),
            ),
            TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
        ),
        (
            _view(
                strided_storage,
                (2, 2),
                (
                    (4, 2),
                    0,
                    (0, 1),
                    NormalizedLayoutTransform((0, 1), (2, 2)),
                ),
            ),
            TensorViewClass.STRIDED_NONCONTIGUOUS,
        ),
    )


class TestAuthenticatedTensorConversion(unittest.TestCase):
    def test_should_preserve_fresh_exact_storage_when_every_layout_class_is_converted(self) -> None:
        # Given: every LAYOUT-001 class presents the same four logical binary64 values.
        views = _layout_views()
        routes = (
            (
                Binary32Bits(),
                TensorConversionRoute.BINARY64_TO_BINARY32_DIRECT_RNE_V1,
                (0x3F800000, 0x40000000, 0x40400000, 0x40800000),
                "fp32",
            ),
            (
                BFloat16Bits(),
                TensorConversionRoute.BINARY64_TO_BFLOAT16_DIRECT_RNE_V1,
                (0x3F80, 0x4000, 0x4040, 0x4080),
                "bf16",
            ),
        )

        # When: each logical layout follows the existing direct tensor conversion facade.
        # Then: exact order, route, shape, freshness and zero-copy input ownership remain.
        for source, expected_class in views:
            self.assertIs(source.descriptor.view_class, expected_class)
            for route, expected_route, expected_bits, expected_dtype in routes:
                with self.subTest(view_class=expected_class, route=expected_route):
                    first = convert_tensor(source, route)
                    second = convert_tensor(source, route)
                    self.assertEqual(first.destination.storage_bits, expected_bits)
                    self.assertEqual(second.destination.storage_bits, expected_bits)
                    self.assertIsNot(
                        first.destination.storage_bits,
                        second.destination.storage_bits,
                    )
                    self.assertEqual(
                        first.destination.descriptor.shape_dimensions,
                        source.descriptor.shape_dimensions,
                    )
                    self.assertEqual(first.destination.descriptor.element_dtype, expected_dtype)
                    self.assertIs(
                        first.destination.descriptor.view_class,
                        TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
                    )
                    self.assertNotEqual(
                        first.destination.descriptor.storage_identity,
                        source.descriptor.storage_identity,
                    )
                    self.assertIs(first.executed_route, expected_route)
                    self.assertEqual(first.materialization_count, 0)

    def test_should_match_frozen_scalar_vectors_when_rank_eight_tensor_is_converted(self) -> None:
        # Given: every finite-output row from the authenticated scalar-conversion KAT.
        raw = _ASSET_PATH.read_bytes()
        routes = cast(dict[str, dict[str, object]], json.loads(raw)["routes"])
        cases = (
            ("fp64_to_fp32_direct_rne_v1", Binary32Bits(), 0x7F800000),
            ("fp64_to_bf16_direct_rne_v1", BFloat16Bits(), 0x7F80),
        )

        # When: rank-eight traversal consumes every finite-output frozen scalar vector.
        # Then: all exact scalar answers and dimensions remain bit-for-bit.
        for route_id, route, exponent_mask in cases:
            vectors = cast(list[dict[str, str]], routes[route_id]["vectors"])
            finite = tuple(
                vector
                for vector in vectors
                if int(vector["expected_destination_bits"], 16) & exponent_mask != exponent_mask
            )
            source_bits = tuple(int(vector["source_bits"], 16) for vector in finite)
            expected_bits = tuple(int(vector["expected_destination_bits"], 16) for vector in finite)
            shape = (1, 1, 1, 1, 1, 1, 1, len(source_bits))
            result = convert_tensor(TensorView.canonical(source_bits, shape, "fp64"), route)
            self.assertEqual(result.destination.storage_bits, expected_bits)
            self.assertEqual(result.destination.descriptor.shape_dimensions, shape)

    def test_should_refuse_invalid_conversion_arguments_when_conversion_is_requested(self) -> None:
        # Given: the original foreign view/route callers and unsupported source dtype.
        # When: authenticated conversion receives those adversarial caller values.
        # Then: all fail before producing destination storage.
        source = TensorView.canonical((0x3FF0000000000000,), (1,), "fp64")
        with self.assertRaises(DataTypeError):
            convert_tensor(object(), Binary32Bits())  # type: ignore[arg-type]  # negative control: foreign view
        with self.assertRaises(DataTypeError):
            convert_tensor(source, object())  # type: ignore[arg-type]  # negative control: foreign route
        with self.assertRaises(DataTypeError):
            convert_tensor(
                TensorView.canonical((0x3F800000,), (1,), "fp32"),
                Binary32Bits(),
            )

    def test_should_refuse_forged_layouts_when_descriptor_relationships_are_checked(self) -> None:
        # Given: the original overlapping strides and substituted allocation identity.
        # When: strong layout construction validates those actual caller fields.
        # Then: every relationship/dimension/dtype violation receives typed refusal.
        storage = (0, 0, 0, 0)
        with self.assertRaises(DataTypeError):
            _view(
                storage,
                (2, 2),
                ((1, 1), 0, (0, 1), NormalizedLayoutTransform.identity(2)),
            )
        other = tuple(range(4))
        self.assertIsNot(storage, other)
        descriptor = TensorViewDescriptor.canonical((4,), id(other), "fp64")
        with self.assertRaises(DataTypeError):
            TensorView(storage, descriptor)
        descriptor_fields = {
            "rank": 2,
            "shape_dimensions": (2, 2),
            "strides_elements": (2, 1),
            "storage_offset_elements": 0,
            "storage_extent_elements": 4,
            "storage_identity": id(storage),
            "axis_order": (0, 1),
            "transform": NormalizedLayoutTransform.identity(2),
            "element_dtype": "fp64",
        }
        invalid_descriptor_fields = (
            {"rank": 9},
            {"shape_dimensions": (0, 2)},
            {"shape_dimensions": (1 << 63, 2)},
            {"strides_elements": (0, 1)},
            {"storage_offset_elements": -1},
            {"storage_extent_elements": 0},
            {"storage_extent_elements": 3},
            {"storage_identity": 0},
            {"axis_order": (1, 0)},
            {"transform": NormalizedLayoutTransform.identity(1)},
            {"element_dtype": "other"},
        )
        for changes in invalid_descriptor_fields:
            with self.subTest(changes=changes), self.assertRaises(DataTypeError):
                TensorViewDescriptor(**(descriptor_fields | changes))  # type: ignore[arg-type]  # negative control: invalid descriptor fields
        with self.assertRaises(DataTypeError):
            NormalizedLayoutTransform((0, 0), (1, 1))
        with self.assertRaises(DataTypeError):
            TensorView.canonical((1 << 64,), (1,), "fp64")

    def test_should_refuse_late_nonfinite_when_tensor_conversion_is_atomic(self) -> None:
        # Given: each original failure occurs only at the final logical element.
        refusals = (
            ((0x3FF0000000000000, 0x7FF8000000000001), Binary32Bits()),
            ((0x3FF0000000000000, 0x47EFF00000000000), BFloat16Bits()),
        )
        # When: exact direct conversion reaches the final nonfinite/overflow word.
        # Then: strict refusal preserves authentic input storage and publishes no result.
        for source_bits, route in refusals:
            view = TensorView.canonical(source_bits, (2,), "fp64")
            before = view.storage_bits
            with self.assertRaises(NonFiniteError):
                convert_tensor(view, route)
            self.assertIs(view.storage_bits, before)

    def test_should_refuse_substituted_identity_when_current_view_is_reauthenticated(self) -> None:
        # Given: an authentic view and a hostile post-construction identity substitution.
        source = TensorView.canonical((0x3FF0000000000000,), (1,), "fp64")
        other = tuple(range(4))
        # When: conversion reauthenticates the current stored descriptor.
        # Then: identity substitution cannot reuse the old view authority.
        object.__setattr__(source.descriptor, "storage_identity", id(other))
        with self.assertRaises(DataTypeError):
            convert_tensor(source, Binary32Bits())


if __name__ == "__main__":
    unittest.main()
