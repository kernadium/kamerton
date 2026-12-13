"""Given/When/Then executable-device tests for dtypes tensor conversion."""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    NonFiniteError,
    NormalizedLayoutTransform,
    TensorConversionResult,
    TensorView,
    TensorViewClass,
    convert_scalar,
    convert_tensor,
)
from tests.data_type.tensor_conversion_test_support import authenticated_conversion_binding
from tests.kernels.kernel_view_test_support import (
    every_view_class,
    layout_view,
    logical_bits,
    require_gpu,
)

pytestmark = pytest.mark.rocm

_KAT_PATH = (
    Path(__file__).resolve().parents[5] / "spec/assets/conversion-kat/scalar-conversion-kat.v1.json"
)


def _mapping(value: object) -> Mapping[str, object]:
    assert isinstance(value, dict)
    return cast("Mapping[str, object]", value)


def _sequence(value: object) -> Sequence[object]:
    assert isinstance(value, list)
    return cast("Sequence[object]", value)


def _view_from_bits(bits: list[int], device: torch.device) -> TensorView:
    tensor = torch.tensor(bits, dtype=torch.uint64, device=device).view(torch.float64)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(1),
    )


def _finite_destination(bits: int, destination_dtype: ElementDataType) -> bool:
    exponent_mask = 0x7F80 if destination_dtype is ElementDataType.BF16 else 0x7F800000
    return bits & exponent_mask != exponent_mask


def _binary64_bits(value: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", value))[0])


@pytest.mark.parametrize(
    ("route_id", "destination_dtype"),
    (
        pytest.param(
            "fp64_to_fp32_direct_rne_v1",
            ElementDataType.FP32,
            id="fp64_to_fp32_direct",
        ),
        pytest.param(
            "fp64_to_bf16_direct_rne_v1",
            ElementDataType.BF16,
            id="fp64_to_bf16_direct",
        ),
    ),
)
class WhenTheCompleteTensorConversionKatExecutesOnTriton:
    def should_match_every_finite_direct_rne_vector(
        self,
        route_id: str,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: every finite vector from one exact asset-derived route
        device = require_gpu()
        document = _mapping(json.loads(_KAT_PATH.read_bytes()))
        route = _mapping(_mapping(document["routes"])[route_id])
        vectors = [_mapping(vector) for vector in _sequence(route["vectors"])]
        finite_vectors = [
            vector
            for vector in vectors
            if _finite_destination(
                int(cast("str", vector["expected_destination_bits"]), 16),
                destination_dtype,
            )
        ]
        source = _view_from_bits(
            [int(cast("str", vector["source_bits"]), 16) for vector in finite_vectors],
            device,
        )
        binding = authenticated_conversion_binding(destination_dtype)

        # When: project-owned uint64 conversion IR executes without an fp32 fallback
        result = convert_tensor(source, binding)

        # Then: every operation-store bit equals the retained direct-route asset
        assert logical_bits(result.destination) == [
            int(cast("str", vector["expected_destination_bits"]), 16) for vector in finite_vectors
        ]
        assert result.materialization_records == ()

    def should_refuse_the_asset_overflow_row_without_exposing_partial_storage(
        self,
        route_id: str,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: the route's finite fp64 input whose destination rounds to infinity
        device = require_gpu()
        document = _mapping(json.loads(_KAT_PATH.read_bytes()))
        route = _mapping(_mapping(document["routes"])[route_id])
        vectors = [_mapping(vector) for vector in _sequence(route["vectors"])]
        overflow = next(
            vector
            for vector in vectors
            if not _finite_destination(
                int(cast("str", vector["expected_destination_bits"]), 16),
                destination_dtype,
            )
        )
        source = _view_from_bits(
            [0x3FF0000000000000, int(cast("str", overflow["source_bits"]), 16)],
            device,
        )
        binding = authenticated_conversion_binding(destination_dtype)
        exposed: TensorConversionResult | None = None

        # When: the private strict flag observes a late nonfinite destination store
        def convert() -> None:
            nonlocal exposed
            exposed = convert_tensor(source, binding)

        # Then: the arithmetic KAT never authorizes nonfinite publication
        with pytest.raises(NonFiniteError):
            convert()
        assert exposed is None


@every_view_class
@pytest.mark.parametrize(
    "destination_dtype",
    (
        pytest.param(ElementDataType.FP32, id="fp32"),
        pytest.param(ElementDataType.BF16, id="bf16"),
    ),
)
class WhenEachTensorConversionLayoutExecutesOnTriton:
    def should_match_direct_scalar_bits_and_preserve_source_ownership(
        self,
        view_class: TensorViewClass,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: an awkward rank-three fp64 view in one representable layout class
        device = require_gpu()
        values = [((index * 31) % 79 - 39) / 23.0 for index in range(30)]
        source = layout_view(
            values,
            (2, 3, 5),
            view_class,
            dtype=torch.float64,
            device=device,
        )
        source_bits = tuple(torch_backend.iter_tensor_payload_bits(source))
        binding = authenticated_conversion_binding(destination_dtype)
        # When: direct descriptor addressing reaches project-owned conversion IR
        result = convert_tensor(source, binding)

        # Then: exact bits, fresh ownership, unchanged shape, and no hidden copy hold
        assert logical_bits(result.destination) == [
            convert_scalar(bits, destination_dtype) for bits in source_bits
        ]
        assert result.destination.descriptor.storage_identity != source.descriptor.storage_identity
        assert result.destination.descriptor.shape_dimensions == (2, 3, 5)
        assert result.destination.view_class is (TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR)
        assert result.materialization_records == ()


class WhenDirectBfloat16NegativeWitnessesExecuteOnTriton:
    def should_never_use_the_forbidden_via_fp32_fallback(self) -> None:
        # Given: all asset inputs whose direct bfloat16 bits differ after fp32 double-rounding
        device = require_gpu()
        document = _mapping(json.loads(_KAT_PATH.read_bytes()))
        witnesses = [
            _mapping(witness)
            for witness in _sequence(
                _mapping(document["negative_witnesses"])["fp64_to_bf16_direct_rne_v1"]
            )
        ]
        source = _view_from_bits(
            [int(cast("str", witness["source_bits"]), 16) for witness in witnesses],
            device,
        )
        binding = authenticated_conversion_binding(ElementDataType.BF16)

        # When: the exact direct provider route executes
        result = convert_tensor(source, binding)

        # Then: each direct result differs from and never substitutes the fp32 path
        observed = logical_bits(result.destination)
        assert observed == [
            int(cast("str", witness["direct_destination_bits"]), 16) for witness in witnesses
        ]
        assert observed != [
            int(cast("str", witness["via_fp32_destination_bits"]), 16) for witness in witnesses
        ]


@pytest.mark.parametrize(
    "destination_dtype",
    (
        pytest.param(ElementDataType.FP32, id="fp32"),
        pytest.param(ElementDataType.BF16, id="bf16"),
    ),
)
class WhenAnAwkwardTensorConversionTailExecutesOnTriton:
    def should_store_every_direct_bit_across_the_fixed_block_boundary(
        self,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: 1,031 fp64 values spanning one full 1,024-element block and a short tail
        device = require_gpu()
        values = [((index * 43) % 113 - 56) / 29.0 for index in range(1031)]
        tensor = torch.tensor(values, dtype=torch.float64, device=device)
        source = torch_backend.admit_tensor(
            tensor,
            NormalizedLayoutTransform.identity(1),
        )
        binding = authenticated_conversion_binding(destination_dtype)
        # When: the fixed pointwise grid masks its final operation-store block
        result = convert_tensor(source, binding)

        # Then: no tail value is dropped, duplicated, or rounded through fp32
        assert logical_bits(result.destination) == [
            convert_scalar(_binary64_bits(value), destination_dtype) for value in values
        ]


@pytest.mark.parametrize(
    "destination_dtype",
    (
        pytest.param(ElementDataType.FP32, id="fp32"),
        pytest.param(ElementDataType.BF16, id="bf16"),
    ),
)
class WhenNonfiniteFp64SourceBitsReachTriton:
    def should_quarantine_the_private_destination_before_publication(
        self,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: a finite prefix followed by one exact quiet-NaN source payload
        device = require_gpu()
        source = _view_from_bits(
            [0x3FF0000000000000, 0x4000000000000000, 0x7FF8000000000001],
            device,
        )
        binding = authenticated_conversion_binding(destination_dtype)
        exposed: TensorConversionResult | None = None

        # When: the private integer status flag observes the late invalid load
        def convert() -> None:
            nonlocal exposed
            exposed = convert_tensor(source, binding)

        # Then: strict failure is atomic and no ordinary TensorView escapes
        with pytest.raises(NonFiniteError):
            convert()
        assert exposed is None
