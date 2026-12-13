"""LAYOUT-001 TensorView descriptor admission and classification evidence."""

import ast
import inspect
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import TensorShape
from kamerton_canonical.data_type import (
    DataTypeError,
    ElementDType,
    NormalizedLayoutTransform,
    NumPyTensorView,
    StorageIdentity,
    TensorView,
    TensorViewClass,
    admit_numpy_tensor_view,
    checked_byte_count,
    identity_transform,
    require_tensor,
)
from kamerton_canonical.data_type import tensor_view as tensor_view_module

_EXPECTED_BYTE_COUNT = 24


class _PointerRebasedStorage:
    def __init__(self, source: NDArray[np.float32]) -> None:
        self.source = source
        self.__array_interface__: dict[str, object] = {
            "shape": (source.size - 1,),
            "typestr": source.dtype.str,
            "data": (int(source.ctypes.data) + source.itemsize, False),
            "strides": None,
            "version": 3,
        }


def _semantic_view(
    *,
    strides_elements: tuple[int, ...] = (2, 1),
    storage_offset_elements: int = 0,
    storage_extent_elements: int = 4,
    axis_order: tuple[int, ...] = (0, 1),
    transform: NormalizedLayoutTransform | None = None,
) -> TensorView:
    return TensorView(
        shape=TensorShape((2, 2)),
        strides_elements=strides_elements,
        storage_offset_elements=storage_offset_elements,
        storage_extent_elements=storage_extent_elements,
        storage_identity=StorageIdentity("allocation:test"),
        axis_order=axis_order,
        transform=identity_transform(2) if transform is None else transform,
        element_dtype=ElementDType.BINARY32,
    )


class WhenNativeArraysEnterTheSingleAdmissionBoundary:
    def should_classify_all_four_permitted_view_classes(self) -> None:
        # Given: four views over one allocation satisfying the ordered class predicates
        allocation = np.arange(24, dtype=np.float32).reshape(4, 6)
        native_views = (
            allocation,
            np.transpose(allocation),
            allocation.reshape(-1)[3:15].reshape(2, 6),
            allocation[::2, ::2],
        )

        # When: the one NumPy adapter admits and classifies each complete descriptor
        admitted = tuple(
            admit_numpy_tensor_view(value, ElementDType.BINARY32) for value in native_views
        )

        # Then: every class occurs exactly once and allocation identity is preserved
        assert tuple(value.layout_class for value in admitted) == tuple(TensorViewClass)
        assert len({value.descriptor.storage_identity for value in admitted}) == 1
        assert admitted[1].descriptor.axis_order == (1, 0)
        assert admitted[1].descriptor.transform.source_axis_for_logical_axis == (1, 0)
        assert admitted[3].descriptor.transform.step_elements != (1, 1)

    def should_admit_rank_zero_as_canonical_and_publish_only_a_read_only_borrow(self) -> None:
        # Given: one owning scalar ndarray
        source = np.asarray(3.0, dtype=np.float32)

        # When: it crosses descriptor admission
        admitted = admit_numpy_tensor_view(source, ElementDType.BINARY32)

        # Then: rank-zero has one logical element and the adapter neither copies nor exposes writes
        assert admitted.layout_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert admitted.descriptor.shape.rank == 0
        assert admitted.descriptor.shape.checked_element_count == 1
        assert np.shares_memory(source, admitted.borrowed_values)
        assert not admitted.borrowed_values.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            admitted.borrowed_values[...] = np.float32(4.0)
        with pytest.raises(ValueError, match="WRITEABLE"):
            admitted.borrowed_values.flags.writeable = True

    def should_bind_distinct_native_views_of_one_external_buffer_to_one_identity(self) -> None:
        # Given: two independent ndarray wrappers over the same complete external buffer
        storage = bytearray(4 * np.dtype(np.float32).itemsize)
        first = np.frombuffer(storage, dtype=np.float32)
        second = np.frombuffer(storage, dtype=np.float32)

        # When: both wrappers cross admission independently
        first_view = admit_numpy_tensor_view(first, ElementDType.BINARY32)
        second_view = admit_numpy_tensor_view(second, ElementDType.BINARY32)

        # Then: the terminal allocation owner, not an incidental memoryview wrapper, is identity
        assert first_view.descriptor.storage_identity == second_view.descriptor.storage_identity

    def should_refuse_direct_construction_around_an_unadmitted_native_array(self) -> None:
        # Given: valid-looking descriptor and array values but no adapter admission token
        descriptor = _semantic_view()
        values = np.arange(4, dtype=np.float32).reshape(2, 2)

        # When: a caller attempts to forge the bounded adapter wrapper directly
        # Then: construction remains exclusive to the single admission function
        with pytest.raises(DataTypeError, match="constructed by NumPy admission"):
            NumPyTensorView(
                descriptor=descriptor,
                layout_class=descriptor.view_class,
                borrowed_values=values,
                storage_owner=values,
                admission_token=object(),
            )

    @pytest.mark.parametrize(
        ("native_view", "message"),
        (
            pytest.param(
                lambda source: source[:, ::-1],
                "negative strides",
                id="reversed-negative-stride",
            ),
            pytest.param(
                lambda source: np.lib.stride_tricks.as_strided(
                    source, shape=(1, 2), strides=(0, source.itemsize), writeable=False
                ),
                "zero strides",
                id="zero-stride-singleton-axis",
            ),
            pytest.param(
                lambda source: np.broadcast_to(source[:1, :1], (2, 2)),
                "broadcast strides",
                id="broadcast-stride",
            ),
            pytest.param(
                lambda source: np.ndarray(
                    shape=(2, 3),
                    dtype=np.float32,
                    buffer=source,
                    strides=(source.itemsize, source.itemsize),
                ),
                "nonoverlap proof",
                id="native-overlap",
            ),
        ),
    )
    def should_refuse_each_expressible_forbidden_stride_form(
        self,
        native_view: Callable[[NDArray[np.float32]], NDArray[np.float32]],
        message: str,
    ) -> None:
        # Given: a distinct native mutation for one forbidden stride class
        source = np.arange(12, dtype=np.float32).reshape(3, 4)
        view = native_view(source)

        # When: it reaches the sole descriptor admission boundary
        # Then: that exact forbidden form fires independently
        with pytest.raises(DataTypeError, match=message):
            admit_numpy_tensor_view(view, ElementDType.BINARY32)

    def should_refuse_a_native_byte_stride_that_cannot_be_normalized_to_elements(self) -> None:
        # Given: NumPy exposes a four-byte element view with a one-byte native stride
        native_view = np.ndarray(shape=(2,), dtype=np.float32, buffer=bytearray(8), strides=(1,))

        # When: native byte metadata is normalized at admission
        # Then: no byte-stride descriptor can leak into the semantic type
        with pytest.raises(DataTypeError, match="byte stride"):
            admit_numpy_tensor_view(native_view, ElementDType.BINARY32)

    def should_refuse_a_view_whose_allocation_origin_requires_pointer_rebasing(self) -> None:
        # Given: an array-interface object presents only a pointer into another allocation
        allocation = np.arange(4, dtype=np.float32)
        native_view = np.asarray(_PointerRebasedStorage(allocation))

        # When: admission tries to bind offset and extent to an allocation origin
        # Then: it refuses the custom owner before asking it for further storage metadata
        with pytest.raises(DataTypeError, match="unsupported terminal owner"):
            admit_numpy_tensor_view(native_view, ElementDType.BINARY32)

    def should_refuse_a_binary_layout_tag_in_place_of_a_complete_descriptor(self) -> None:
        # Given: a bare row-major tag string without strides, offset, extent, transform, or identity

        # When: it is offered to the NumPy admission adapter
        # Then: the boundary requires an ndarray and never expands the tag implicitly
        with pytest.raises(DataTypeError, match="binary layout tag"):
            admit_numpy_tensor_view("row_major", ElementDType.BINARY32)

    def should_refuse_a_mismatched_or_unavailable_native_dtype_route(self) -> None:
        # Given: float32 storage paired with a different typed identity or unavailable bf16 route
        source = np.arange(4, dtype=np.float32)

        # When: exact dtype admission is attempted
        # Then: neither relabeling nor physical-container substitution is accepted
        with pytest.raises(DataTypeError, match="does not match"):
            admit_numpy_tensor_view(source, ElementDType.UNSIGNED32)
        with pytest.raises(DataTypeError, match="no admitted native bf16"):
            admit_numpy_tensor_view(source, ElementDType.BFLOAT16)

    def should_translate_an_invalid_native_shape_to_the_data_type_boundary(self) -> None:
        # Given: NumPy shapes with a zero dimension or rank above the protected maximum
        empty = np.empty((0,), dtype=np.float32)
        rank_nine = np.empty((1,) * 9, dtype=np.float32)

        # When: each enters the NumPy adapter
        # Then: the configuration-owned shape refusal is translated into DataTypeError
        with pytest.raises(DataTypeError, match="not an admitted TensorShape"):
            admit_numpy_tensor_view(empty, ElementDType.BINARY32)
        with pytest.raises(DataTypeError, match="not an admitted TensorShape"):
            admit_numpy_tensor_view(rank_nine, ElementDType.BINARY32)


class WhenTheSemanticDescriptorIsConstructedDirectly:
    def should_be_stdlib_only_nonowning_and_immutable(self) -> None:
        # Given: the descriptor module source and one complete descriptor
        source = Path(tensor_view_module.__file__).read_text(encoding="utf-8")
        syntax = ast.parse(source)
        imports = {
            alias.name.partition(".")[0]
            for statement in ast.walk(syntax)
            if isinstance(statement, ast.Import)
            for alias in statement.names
        }
        descriptor = _semantic_view()
        field_name = "storage_offset_elements"

        # When: dependencies, storage fields, array hooks, and mutation are inspected
        fields = inspect.signature(TensorView).parameters

        # Then: no NumPy/storage object or weakening field enters the frozen semantic value
        assert "numpy" not in imports
        assert "storage" not in fields
        assert "byte_strides" not in fields
        assert "base_pointer" not in fields
        assert "layout" not in fields
        assert "__array__" not in TensorView.__dict__
        assert "__array__" not in NumPyTensorView.__dict__
        with pytest.raises(FrozenInstanceError):
            setattr(descriptor, field_name, 1)

    @pytest.mark.parametrize(
        ("construct", "message"),
        (
            pytest.param(
                lambda: _semantic_view(strides_elements=(-2, 1)),
                "positive unsigned",
                id="negative-element-stride",
            ),
            pytest.param(
                lambda: _semantic_view(strides_elements=(0, 1)),
                "positive unsigned",
                id="zero-element-stride",
            ),
            pytest.param(
                lambda: _semantic_view(strides_elements=(1, 1)),
                "nonoverlap proof",
                id="overlap",
            ),
            pytest.param(
                lambda: _semantic_view(strides_elements=(1,)),
                "count must equal",
                id="stride-rank",
            ),
            pytest.param(
                lambda: _semantic_view(storage_offset_elements=-1),
                "unsigned 64-bit",
                id="negative-offset",
            ),
            pytest.param(
                lambda: _semantic_view(storage_extent_elements=0),
                "positive unsigned",
                id="zero-extent",
            ),
            pytest.param(
                lambda: _semantic_view(storage_extent_elements=3),
                "maximum address",
                id="out-of-bounds",
            ),
            pytest.param(
                lambda: _semantic_view(axis_order=(0, 0)),
                "exact axis permutation",
                id="axis-permutation",
            ),
            pytest.param(
                lambda: _semantic_view(axis_order=(1, 0)),
                "slowest-changing",
                id="axis-order-direction",
            ),
            pytest.param(
                lambda: _semantic_view(
                    transform=NormalizedLayoutTransform(
                        source_axis_for_logical_axis=(0, 0),
                        step_elements=(1, 1),
                    )
                ),
                "exact axis permutation",
                id="transform-permutation",
            ),
            pytest.param(
                lambda: _semantic_view(
                    transform=NormalizedLayoutTransform(
                        source_axis_for_logical_axis=(0, 1),
                        step_elements=(1, 0),
                    )
                ),
                "positive unsigned",
                id="transform-zero-step",
            ),
            pytest.param(
                lambda: _semantic_view(
                    transform=NormalizedLayoutTransform(
                        source_axis_for_logical_axis=(0,),
                        step_elements=(1,),
                    )
                ),
                "transform rank",
                id="transform-rank",
            ),
            pytest.param(
                lambda: _semantic_view(
                    strides_elements=(0xFFFF_FFFF_FFFF_FFFF, 1),
                    storage_extent_elements=0xFFFF_FFFF_FFFF_FFFF,
                ),
                "overflows unsigned",
                id="address-overflow",
            ),
        ),
    )
    def should_refuse_each_invalid_descriptor_field_or_checked_operation(
        self, construct: Callable[[], TensorView], message: str
    ) -> None:
        # Given: one otherwise-valid descriptor with a single adjacent mutation
        # When: the semantic descriptor validates once
        # Then: the mutation refuses before any storage access
        with pytest.raises(DataTypeError, match=message):
            construct()

    def should_validate_the_deferred_dtype_as_a_typed_identity(self) -> None:
        # Given: a raw string has the spelling of a current dtype identity

        # When: it is substituted for the strong dtype slot
        # Then: descriptor construction refuses the untyped substitute
        with pytest.raises(DataTypeError, match="exact ElementDType"):
            replace(_semantic_view(), element_dtype=cast(ElementDType, "fp32"))
        with pytest.raises(DataTypeError, match="exact StorageIdentity"):
            replace(
                _semantic_view(),
                storage_identity=cast(StorageIdentity, "allocation:test"),
            )
        with pytest.raises(DataTypeError, match="printable token"):
            StorageIdentity("allocation with whitespace")

    def should_check_byte_count_multiplication_in_unsigned_64_bit_space(self) -> None:
        # Given: one lawful count-width pair and one overflowing pair

        # When: record byte counts are derived
        # Then: the lawful product is exact and overflow refuses before allocation
        assert checked_byte_count(6, 4) == _EXPECTED_BYTE_COUNT
        with pytest.raises(DataTypeError, match="overflows unsigned"):
            checked_byte_count(1 << 63, 2)


class WhenRequireTensorPreservesItsLawfulCompatibilityBoundary:
    def should_return_the_original_valid_view_without_copying(self) -> None:
        # Given: a lawful transposed float32 view
        source = np.transpose(np.arange(6, dtype=np.float32).reshape(2, 3))

        # When: the existing compatibility helper routes through layout admission
        admitted = require_tensor(source, np.float32, (3, 2), "input")

        # Then: dtype and shape behavior remain exact and no hidden materialization occurs
        assert admitted is source

    @pytest.mark.parametrize(
        "source",
        (
            pytest.param(np.arange(6, dtype=np.float32).reshape(2, 3)[:, ::-1], id="reversed"),
            pytest.param(np.broadcast_to(np.ones((1,), dtype=np.float32), (3,)), id="broadcast"),
            pytest.param(
                np.lib.stride_tricks.as_strided(
                    np.arange(4, dtype=np.float32),
                    shape=(2, 2),
                    strides=(4, 4),
                    writeable=False,
                ),
                id="overlap",
            ),
        ),
    )
    def should_refuse_a_forbidden_layout_before_the_numeric_core(
        self, source: NDArray[np.float32]
    ) -> None:
        # Given: the array has the expected dtype and logical shape but a forbidden layout

        # When: it routes through the one descriptor admission boundary
        # Then: layout refusal is surfaced without copying or entering arithmetic
        with pytest.raises(DataTypeError, match="invalid TensorView layout"):
            require_tensor(source, np.float32, source.shape, "input")
