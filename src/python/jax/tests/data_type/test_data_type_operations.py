"""Given/When/Then coverage for the python_jax data-type facade."""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pytest
from numpy.typing import DTypeLike

from kamerton_jax import data_type
from kamerton_jax._internal import data_type_backend, jax_backend
from kamerton_jax.data_type import (
    DataTypeError,
    DataTypeErrorCode,
    ElementDataType,
    TensorView,
    TensorViewClass,
    convert_scalar,
    convert_tensor,
    validate_finite,
)
from kamerton_jax.kernels import dtype_conversion

_FINAL_ROOT = Path(__file__).resolve().parents[5]
_KAT_PATH = _FINAL_ROOT / "spec/assets/conversion-kat/scalar-conversion-kat.v1.json"
_ROUTES = (
    ("fp64_to_fp32_direct_rne_v1", ElementDataType.FP32, 0x7F80_0000),
    ("fp64_to_bf16_direct_rne_v1", ElementDataType.BF16, 0x7F80),
)


class _ShapedValue(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...


def _mapping(value: object) -> Mapping[str, object]:
    assert isinstance(value, dict)
    return cast("Mapping[str, object]", value)


def _sequence(value: object) -> Sequence[object]:
    assert isinstance(value, list)
    return cast("Sequence[object]", value)


def _kat_document() -> Mapping[str, object]:
    return _mapping(json.loads(_KAT_PATH.read_bytes()))


def _binary64_from_bits(bits: int) -> float:
    return cast(float, struct.unpack("<d", struct.pack("<Q", bits))[0])


def _rocm_view(values: np.ndarray) -> TensorView:
    if values.dtype in (np.dtype(np.float64), np.dtype(np.uint64)):
        assert jax_backend.exact_x64_host_dtypes_enabled(), (
            "exact fp64/uint64 device fixtures require JAX_ENABLE_X64=1"
        )
    view = jax_backend.admit_host_array(values)
    assert jax_backend.is_rocm_device(view), (
        "the focused physical route requires the JAX ROCm PJRT backend"
    )
    return view


def _destination_bits(view: TensorView) -> list[int]:
    values = np.asarray(jax_backend.copy_to_host(view))
    if view.descriptor.element_dtype is ElementDataType.FP32:
        return cast(list[int], values.view(np.uint32).tolist())
    return cast(list[int], values.view(np.uint16).tolist())


class WhenTheDataTypeFacadeIsObserved:
    def should_expose_three_distinct_operations(self) -> None:
        # Given: the complete python_jax dtype facade and its separate logical kernel operation
        expected_operations = ("convert_scalar", "convert_tensor", "validate_finite")

        # When: its public surface and conversion callables are inspected
        exposed = tuple(data_type.__all__)

        # Then: all three facade operations exist and tensor conversion is not the kernel alias
        assert all(operation in exposed for operation in expected_operations)
        assert cast(object, convert_tensor) is not cast(object, dtype_conversion)


class WhenScalarConversionExecutes:
    def should_match_every_finite_direct_rne_kat(self) -> None:
        # Given: both retained scalar routes, including midpoint and subnormal edge rows
        routes = _mapping(_kat_document()["routes"])

        # When: every row with a finite destination executes through the shared family leaf
        observed: dict[str, list[int]] = {}
        expected: dict[str, list[int]] = {}
        for route_identifier, destination_dtype, exponent_mask in _ROUTES:
            vectors = [
                _mapping(vector)
                for vector in _sequence(_mapping(routes[route_identifier])["vectors"])
            ]
            finite_vectors = [
                vector
                for vector in vectors
                if int(cast(str, vector["expected_destination_bits"]), 16) & exponent_mask
                != exponent_mask
            ]
            observed[route_identifier] = [
                convert_scalar(
                    _binary64_from_bits(int(cast(str, vector["source_bits"]), 16)),
                    destination_dtype,
                )
                for vector in finite_vectors
            ]
            expected[route_identifier] = [
                int(cast(str, vector["expected_destination_bits"]), 16) for vector in finite_vectors
            ]

        # Then: both complete finite vectors match their retained exact destination bits
        assert observed == expected

    def should_avoid_double_rounding_for_every_bfloat16_negative_witness(self) -> None:
        # Given: all retained fp64 values whose direct and via-fp32 bfloat16 results differ
        witnesses = _sequence(
            _mapping(_kat_document()["negative_witnesses"])["fp64_to_bf16_direct_rne_v1"]
        )

        # When: python_jax delegates each scalar conversion directly to the shared bfloat16 leaf
        observed = [
            convert_scalar(
                _binary64_from_bits(int(cast(str, _mapping(row)["source_bits"]), 16)),
                ElementDataType.BF16,
            )
            for row in witnesses
        ]

        # Then: direct bits match and never equal the forbidden double-rounded path
        assert observed == [
            int(cast(str, _mapping(row)["direct_destination_bits"]), 16) for row in witnesses
        ]
        assert observed != [
            int(cast(str, _mapping(row)["via_fp32_destination_bits"]), 16) for row in witnesses
        ]

    @pytest.mark.parametrize(
        ("source_bits", "destination_dtype"),
        (
            pytest.param(0x7FF0_0000_0000_0000, ElementDataType.FP32, id="infinite_source"),
            pytest.param(0x7FF8_0000_0000_0001, ElementDataType.BF16, id="nan_source"),
            pytest.param(0x47EF_FFFF_F000_0000, ElementDataType.FP32, id="fp32_overflow"),
            pytest.param(0x47EF_F000_0000_0000, ElementDataType.BF16, id="bf16_overflow"),
        ),
    )
    def should_refuse_nonfinite_source_or_destination(
        self,
        source_bits: int,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: one strict route whose source or rounded destination is nonfinite

        # When: scalar conversion reaches its finite publication barrier
        with pytest.raises(DataTypeError) as captured:
            convert_scalar(_binary64_from_bits(source_bits), destination_dtype)

        # Then: no destination bits publish and the refusal has the strict identity
        assert captured.value.code is DataTypeErrorCode.NONFINITE

    def should_refuse_type_or_destination_substitution(self) -> None:
        # Given: an integer source and the representation-only fp16 destination

        # When: each value reaches the closed direct-route boundary
        with pytest.raises(DataTypeError) as source_error:
            convert_scalar(cast(float, 1), ElementDataType.FP32)
        with pytest.raises(DataTypeError) as destination_error:
            convert_scalar(1.0, ElementDataType.FP16)

        # Then: source and destination failures retain distinct typed identities
        assert source_error.value.code is DataTypeErrorCode.UNSUPPORTED_SOURCE_DTYPE
        assert destination_error.value.code is DataTypeErrorCode.UNSUPPORTED_DESTINATION_DTYPE


class WhenTensorDataTypeRouteIsInvalid:
    def should_authenticate_destination_before_inspecting_source(self) -> None:
        # Given: a poison source and an unsupported destination dtype

        # When: conversion resolves its closed destination route
        with pytest.raises(DataTypeError) as captured:
            convert_tensor(cast(TensorView, object()), ElementDataType.FP16)

        # Then: destination refusal is stable and the poison source remains uninspected
        assert captured.value.code is DataTypeErrorCode.UNSUPPORTED_DESTINATION_DTYPE

    def should_refuse_non_fp64_tensor_source_without_device_execution(self) -> None:
        # Given: one otherwise authenticated fp32 TensorView
        source = jax_backend.admit_host_array(np.asarray([1.0], dtype=np.float32))

        # When: the dtypes conversion boundary validates its distinct fp64 source contract
        with pytest.raises(DataTypeError) as captured:
            convert_tensor(source, ElementDataType.BF16)

        # Then: kernel-style fp32 conversion never substitutes for dtypes.convert_tensor
        assert captured.value.code is DataTypeErrorCode.UNSUPPORTED_SOURCE_DTYPE

    def should_refuse_cpu_without_host_conversion_fallback(self) -> None:
        # Given: one valid fp64 view in a process selecting JAX CPU
        assert jax_backend.exact_x64_host_dtypes_enabled(), (
            "the exact fp64 CPU fixture requires JAX_ENABLE_X64=1"
        )
        source = jax_backend.admit_host_array(np.asarray([1.0], dtype=np.float64))
        assert not jax_backend.is_rocm_device(source), "the CPU refusal runs in the CPU test lane"

        # When: tensor conversion and finite validation reach their device ports
        with pytest.raises(DataTypeError) as conversion_error:
            convert_tensor(source, ElementDataType.FP32)
        with pytest.raises(DataTypeError) as finite_error:
            validate_finite(source)

        # Then: neither operation copies payloads through a host numerical fallback
        assert conversion_error.value.code is DataTypeErrorCode.ROCM_DEVICE_REQUIRED
        assert finite_error.value.code is DataTypeErrorCode.ROCM_DEVICE_REQUIRED

    def should_refuse_fp16_finite_validation_before_device_execution(self) -> None:
        # Given: one admitted representation-only fp16 view
        source = jax_backend.admit_host_array(np.asarray([1.0], dtype=np.float16))

        # When: the value reaches the closed finite-validation dtype set
        with pytest.raises(DataTypeError) as captured:
            validate_finite(source)

        # Then: the fp16 refusal never becomes an execution route
        assert captured.value.code is DataTypeErrorCode.UNSUPPORTED_SOURCE_DTYPE


@pytest.mark.rocm
class WhenTensorConversionExecutesOnRocm:
    @pytest.mark.parametrize(
        ("route_identifier", "destination_dtype", "exponent_mask"),
        (
            pytest.param(
                "fp64_to_fp32_direct_rne_v1",
                ElementDataType.FP32,
                0x7F80_0000,
                id="fp64_to_fp32_direct",
            ),
            pytest.param(
                "fp64_to_bf16_direct_rne_v1",
                ElementDataType.BF16,
                0x7F80,
                id="fp64_to_bf16_direct",
            ),
        ),
    )
    def should_match_every_finite_kat_in_fresh_device_storage(
        self,
        route_identifier: str,
        destination_dtype: ElementDataType,
        exponent_mask: int,
    ) -> None:
        # Given: every finite source bit pattern from one retained route
        routes = _mapping(_kat_document()["routes"])
        vectors = [
            _mapping(vector)
            for vector in _sequence(_mapping(routes[route_identifier])["vectors"])
            if int(cast(str, _mapping(vector)["expected_destination_bits"]), 16) & exponent_mask
            != exponent_mask
        ]
        source_bits = [int(cast(str, row["source_bits"]), 16) for row in vectors]
        source = _rocm_view(np.asarray(source_bits, dtype=np.uint64).view(np.float64))

        # When: the direct JAX conversion executes without an intermediate dtype
        result = convert_tensor(source, destination_dtype)

        # Then: exact KAT bits, route, shape, ownership, and no materialization are published
        assert _destination_bits(result.destination) == [
            int(cast(str, row["expected_destination_bits"]), 16) for row in vectors
        ]
        assert result.route_identifier == route_identifier
        assert result.source_dtype is ElementDataType.FP64
        assert result.destination_dtype is destination_dtype
        assert result.destination.descriptor.shape_dimensions == (len(vectors),)
        assert result.destination.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert result.destination.descriptor.storage_identity != source.descriptor.storage_identity
        assert result.materialization_record_count == 0

    def should_preserve_direct_bfloat16_negative_witnesses(self) -> None:
        # Given: every retained fp64 value erased or changed by an fp32 intermediary
        witnesses = [
            _mapping(row)
            for row in _sequence(
                _mapping(_kat_document()["negative_witnesses"])["fp64_to_bf16_direct_rne_v1"]
            )
        ]
        source = _rocm_view(
            np.asarray(
                [int(cast(str, row["source_bits"]), 16) for row in witnesses],
                dtype=np.uint64,
            ).view(np.float64)
        )

        # When: the JAX fp64-to-bfloat16 route executes directly
        result = convert_tensor(source, ElementDataType.BF16)

        # Then: every direct bit differs from the forbidden double-rounded result
        observed = _destination_bits(result.destination)
        assert observed == [int(cast(str, row["direct_destination_bits"]), 16) for row in witnesses]
        assert observed != [
            int(cast(str, row["via_fp32_destination_bits"]), 16) for row in witnesses
        ]

    def should_consume_only_scalar_device_status_at_publication(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one asymmetric fp64 tensor and an observer around JAX host transfers
        source = _rocm_view(np.asarray([[1.25, -2.5], [3.75, 4.5]], dtype=np.float64))
        transferred_shapes: list[tuple[int, ...]] = []
        original_read_finite_status = data_type_backend._read_finite_status

        def capture_status(value: object, element_dtype: ElementDataType) -> None:
            transferred_shapes.append(cast(_ShapedValue, value).shape)
            original_read_finite_status(cast(Any, value), element_dtype)

        monkeypatch.setattr(data_type_backend, "_read_finite_status", capture_status)

        # When: conversion and finite validation cross their synchronous refusal barriers
        result = convert_tensor(source, ElementDataType.FP32)
        validate_finite(result.destination)

        # Then: only two rank-zero status values cross to host; no tensor payload does
        assert transferred_shapes == [(), ()]
        assert result.destination.descriptor.shape_dimensions == (2, 2)

    def should_apply_an_admitted_zero_copy_transpose_without_source_materialization(self) -> None:
        # Given: one asymmetric canonical fp64 owner and its authenticated logical transpose
        physical = _rocm_view(np.asarray([[1.0, 2.0, 3.0], [5.0, 7.0, 11.0]], dtype=np.float64))
        source = jax_backend.transpose_rank_two(physical)

        # When: elementwise conversion consumes the logical transformed view
        result = convert_tensor(source, ElementDataType.FP32)

        # Then: logical order and shape are preserved in a fresh canonical destination
        observed = np.asarray(jax_backend.copy_to_host(result.destination))
        assert observed.tolist() == [[1.0, 5.0], [2.0, 7.0], [3.0, 11.0]]
        assert result.destination.descriptor.shape_dimensions == (3, 2)
        assert result.destination.descriptor.storage_identity not in {
            source.descriptor.storage_identity,
            physical.descriptor.storage_identity,
        }

    @pytest.mark.parametrize(
        ("source_bits", "destination_dtype"),
        (
            pytest.param(0x7FF8_0000_0000_0001, ElementDataType.FP32, id="nan_source"),
            pytest.param(0x47EF_FFFF_F000_0000, ElementDataType.FP32, id="fp32_overflow"),
            pytest.param(0x47EF_F000_0000_0000, ElementDataType.BF16, id="bf16_overflow"),
        ),
    )
    def should_refuse_nonfinite_storage_without_publishing_partial_result(
        self,
        source_bits: int,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: one source whose load or destination conversion is nonfinite
        source = _rocm_view(np.asarray([source_bits], dtype=np.uint64).view(np.float64))

        # When: the aggregate private device status reaches publication
        with pytest.raises(DataTypeError) as captured:
            convert_tensor(source, destination_dtype)

        # Then: the operation atomically refuses under the strict identity
        assert captured.value.code is DataTypeErrorCode.NONFINITE


@pytest.mark.rocm
class WhenTensorFiniteValidationExecutesOnRocm:
    def should_accept_every_executable_finite_dtype_without_mutating_storage(self) -> None:
        # Given: one finite device tensor for every executable numeric storage dtype
        views = (
            _rocm_view(np.asarray([1.0, -0.0], dtype=np.float64)),
            _rocm_view(np.asarray([1.0, -0.0], dtype=np.float32)),
            dtype_conversion(
                _rocm_view(np.asarray([1.0, -0.0], dtype=np.float32)),
                ElementDataType.BF16,
            ).result,
            _rocm_view(np.asarray([0, 255], dtype=np.uint8)),
            _rocm_view(np.asarray([-128, 127], dtype=np.int8)),
            _rocm_view(np.asarray([0, 0xFFFF_FFFF], dtype=np.uint32)),
            _rocm_view(np.asarray([0, 0xFFFF_FFFF_FFFF_FFFF], dtype=np.uint64)),
        )
        identities = tuple(view.descriptor.storage_identity for view in views)

        # When: each view executes one read-only device finite check
        for view in views:
            assert jax_backend.is_rocm_device(view), (
                "the focused physical route requires the JAX ROCm PJRT backend"
            )
            validate_finite(view)

        # Then: all allocation identities and exact values remain unchanged
        assert tuple(view.descriptor.storage_identity for view in views) == identities
        assert [np.asarray(jax_backend.copy_to_host(view)).tolist() for view in views] == [
            [1.0, -0.0],
            [1.0, -0.0],
            [1.0, -0.0],
            [0, 255],
            [-128, 127],
            [0, 0xFFFF_FFFF],
            [0, 0xFFFF_FFFF_FFFF_FFFF],
        ]

    @pytest.mark.parametrize(
        ("dtype", "value"),
        (
            pytest.param(np.float64, float("nan"), id="fp64_nan"),
            pytest.param(np.float32, float("inf"), id="fp32_infinity"),
        ),
    )
    def should_refuse_nonfinite_tensor_without_changing_its_identity(
        self,
        dtype: DTypeLike,
        value: float,
    ) -> None:
        # Given: one nonfinite device view and its retained storage identity
        source = _rocm_view(np.asarray([value], dtype=dtype))
        identity = source.descriptor.storage_identity

        # When: the private device status is synchronously authenticated
        with pytest.raises(DataTypeError) as captured:
            validate_finite(source)

        # Then: strict refusal leaves the borrowed allocation unchanged
        assert captured.value.code is DataTypeErrorCode.NONFINITE
        assert source.descriptor.storage_identity == identity
