"""Focused remaining controls for native and semantic TensorView admission."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.configuration import TensorShape
from kamerton_canonical.data_type import (
    DataTypeError,
    ElementDType,
    NormalizedLayoutTransform,
    StorageIdentity,
    TensorView,
    admit_numpy_tensor_view,
    canonical_row_major_strides,
    classify_tensor_view,
    identity_transform,
)
from kamerton_canonical.data_type import numpy_tensor_view as numpy_view_core


class _BufferOwner:
    def __init__(self) -> None:
        self.storage = bytearray(16)

    def __buffer__(self, flags: int) -> memoryview:
        del flags
        return memoryview(self.storage)


def _descriptor() -> TensorView:
    return TensorView(
        shape=TensorShape((2, 2)),
        strides_elements=(2, 1),
        storage_offset_elements=0,
        storage_extent_elements=4,
        storage_identity=StorageIdentity("allocation:remaining-edges"),
        axis_order=(0, 1),
        transform=identity_transform(2),
        element_dtype=ElementDType.BINARY32,
    )


class WhenNativeDTypeAndOwnerLeavesAreEvaluated:
    @pytest.mark.parametrize(
        ("element_dtype", "native_dtype"),
        (
            pytest.param(ElementDType.BINARY16, np.dtype(np.float16), id="binary16"),
            pytest.param(ElementDType.BINARY32, np.dtype(np.float32), id="binary32"),
            pytest.param(ElementDType.BINARY64, np.dtype(np.float64), id="binary64"),
            pytest.param(ElementDType.UNSIGNED32, np.dtype(np.uint32), id="unsigned32"),
        ),
    )
    def should_map_each_admitted_native_dtype(
        self, element_dtype: ElementDType, native_dtype: np.dtype[Any]
    ) -> None:
        # Given: one element dtype with native NumPy storage
        # When: the adapter resolves its exact dtype
        resolved = numpy_view_core._numpy_dtype(element_dtype)
        # Then: the native identity is exact
        assert resolved == native_dtype

    @pytest.mark.parametrize(
        ("element_dtype", "message"),
        (
            pytest.param(
                ElementDType.BFLOAT16,
                "no admitted native bf16",
                id="bfloat16",
            ),
            pytest.param(
                cast(ElementDType, "fp32"),
                "exact ElementDType",
                id="foreign-dtype",
            ),
        ),
    )
    def should_refuse_an_unadmitted_native_dtype(
        self, element_dtype: ElementDType, message: str
    ) -> None:
        # Given: one dtype outside the admitted native NumPy storage roster
        # When: native dtype resolution validates it
        # Then: it cannot masquerade as admitted storage
        with pytest.raises(DataTypeError, match=message):
            numpy_view_core._numpy_dtype(element_dtype)

    def should_refuse_a_memoryview_over_a_custom_underlying_owner(self) -> None:
        # Given: an exact memoryview whose underlying owner is outside the closed owner roster
        view = memoryview(_BufferOwner())

        # When: owner authentication inspects the direct underlying object
        # Then: custom buffer behavior is not retained
        with pytest.raises(DataTypeError, match="unsupported underlying owner"):
            numpy_view_core._validated_memoryview_underlying_owner(view)

    def should_detect_a_cycle_before_following_a_repeated_base(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid two-node ndarray ancestry with its identity function fault-injected
        allocation = np.arange(4, dtype=np.float32)
        view = allocation[:]
        monkeypatch.setattr(numpy_view_core, "id", lambda _value: 1, raising=False)

        # When: base-chain traversal observes the repeated authenticated identity
        # Then: it refuses rather than looping
        with pytest.raises(DataTypeError, match="base chain is cyclic"):
            numpy_view_core._allocation_and_owner(view)

    @pytest.mark.parametrize(
        ("owner", "message"),
        (
            pytest.param(object(), "implicit base-pointer rebasing", id="foreign-owner"),
            pytest.param(
                bytearray(32),
                "cannot be bound without pointer rebasing",
                id="oversized-byte-storage",
            ),
        ),
    )
    def should_refuse_an_invalid_terminal_owner(self, owner: object, message: str) -> None:
        # Given: one allocation paired with an invalid terminal owner
        allocation = np.arange(4, dtype=np.float32)

        # When: terminal-owner validation binds the allocation extent
        # Then: the invalid binding refuses
        with pytest.raises(DataTypeError, match=message):
            numpy_view_core._validated_storage_owner(allocation, owner)

    def should_refuse_a_noncontiguous_origin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a noncontiguous allocation root selected by a mutated ancestry projection
        transposed = np.arange(12, dtype=np.float32).reshape(3, 4)[::2, :]
        monkeypatch.setattr(
            numpy_view_core,
            "_allocation_and_owner",
            lambda _array: (transposed, transposed),
        )

        # When: storage-origin validation runs
        # Then: a base pointer cannot be inferred from noncontiguous storage
        with pytest.raises(DataTypeError, match="origin cannot be established"):
            numpy_view_core._storage_bounds(transposed)

    def should_refuse_a_zero_extent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: an exact but empty native allocation
        empty = np.empty((0,), dtype=np.float32)
        monkeypatch.setattr(
            numpy_view_core,
            "_allocation_and_owner",
            lambda _array: (empty, empty),
        )

        # When: its extent is authenticated
        # Then: zero-byte storage refuses
        with pytest.raises(DataTypeError, match="extent must be positive"):
            numpy_view_core._storage_bounds(empty)

    def should_refuse_an_element_stride_above_the_unsigned_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a normal native stride and a deliberately tiny arithmetic ceiling
        value = np.arange(4, dtype=np.float32)[::2]
        monkeypatch.setattr(numpy_view_core, "_UINT64_MAXIMUM", 1)

        # When: element-stride arithmetic crosses the stand-in ceiling
        # Then: it refuses rather than widening
        with pytest.raises(DataTypeError, match="stride exceeds"):
            numpy_view_core._element_strides(value)


class WhenNativeAdmissionDerivedMetadataIsInconsistent:
    def should_refuse_a_zero_element_width(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a zero-width native dtype admitted only through a fault-injected dtype resolver
        value = np.empty((1,), dtype=np.dtype("V0"))
        monkeypatch.setattr(numpy_view_core, "_numpy_dtype", lambda _dtype: value.dtype)

        # When: public native admission validates element width
        # Then: zero width refuses before shape or storage derivation
        with pytest.raises(DataTypeError, match="element width must be positive"):
            admit_numpy_tensor_view(value, ElementDType.BINARY32)

    @pytest.mark.parametrize(
        ("origin_delta", "extent_delta", "message"),
        (
            pytest.param(1, 0, "implicit base-pointer rebasing", id="negative-offset"),
            pytest.param(-1, 0, "implicit base-pointer rebasing", id="unaligned-offset"),
            pytest.param(0, -1, "not an exact logical-element extent", id="unaligned-extent"),
        ),
    )
    def should_refuse_an_invalid_derived_offset_or_extent(
        self,
        origin_delta: int,
        extent_delta: int,
        message: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an exact array with one inconsistent storage-bound field
        value = np.arange(4, dtype=np.float32)
        address = int(value.ctypes.data)
        monkeypatch.setattr(
            numpy_view_core,
            "_storage_bounds",
            lambda _value: numpy_view_core._StorageBounds(
                owner=value,
                origin_address=address + origin_delta,
                extent_bytes=int(value.nbytes) + extent_delta,
            ),
        )

        # When: public admission derives logical offset and extent
        # Then: the inconsistent native metadata refuses
        with pytest.raises(DataTypeError, match=message):
            admit_numpy_tensor_view(value, ElementDType.BINARY32)


class WhenSemanticTensorViewNominalBoundariesAreForged:
    @pytest.mark.parametrize(
        ("construct", "message"),
        (
            pytest.param(
                lambda: NormalizedLayoutTransform(
                    source_axis_for_logical_axis=cast(tuple[int, ...], [0]),
                    step_elements=(1,),
                ),
                "source axes must be an immutable tuple",
                id="transform-axes-list",
            ),
            pytest.param(
                lambda: NormalizedLayoutTransform(
                    source_axis_for_logical_axis=(0,),
                    step_elements=cast(tuple[int, ...], [1]),
                ),
                "steps must be an immutable tuple",
                id="transform-steps-list",
            ),
            pytest.param(
                lambda: NormalizedLayoutTransform(
                    source_axis_for_logical_axis=(0,),
                    step_elements=(1, 1),
                ),
                "equal lengths",
                id="transform-length-mismatch",
            ),
            pytest.param(
                lambda: canonical_row_major_strides(cast(TensorShape, object())),
                "shape must be an exact",
                id="foreign-shape-for-strides",
            ),
            pytest.param(
                lambda: replace(_descriptor(), shape=cast(TensorShape, object())),
                "shape must be an exact",
                id="foreign-descriptor-shape",
            ),
            pytest.param(
                lambda: replace(
                    _descriptor(),
                    transform=cast(NormalizedLayoutTransform, object()),
                ),
                "transform must be an exact",
                id="foreign-transform",
            ),
            pytest.param(
                lambda: replace(
                    _descriptor(),
                    strides_elements=cast(tuple[int, ...], [2, 1]),
                ),
                "strides_elements must be an immutable",
                id="stride-list",
            ),
            pytest.param(
                lambda: replace(
                    _descriptor(),
                    axis_order=cast(tuple[int, ...], [0, 1]),
                ),
                "axis_order must be an immutable",
                id="axis-list",
            ),
            pytest.param(
                lambda: classify_tensor_view(cast(TensorView, object())),
                "view must be an exact",
                id="foreign-classification-view",
            ),
        ),
    )
    def should_refuse_a_foreign_nominal_value(
        self, construct: Callable[[], object], message: str
    ) -> None:
        # Given: one nominal boundary replaced with a structurally plausible foreign value
        # When: semantic validation executes
        # Then: exact contract types are required
        with pytest.raises(DataTypeError, match=message):
            construct()

    def should_refuse_a_forged_shape_projection_count(self) -> None:
        # Given: an otherwise valid TensorShape whose retained count was forged after construction
        descriptor = _descriptor()
        forged_shape = object.__new__(TensorShape)
        object.__setattr__(forged_shape, "dimensions", descriptor.shape.dimensions)
        object.__setattr__(forged_shape, "checked_element_count", 5)

        # When: TensorView rederives the element count from dimensions
        # Then: the forged projection refuses
        with pytest.raises(DataTypeError, match="checked element count does not match"):
            replace(descriptor, shape=forged_shape)
