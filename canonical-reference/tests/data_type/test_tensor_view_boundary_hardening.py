"""Adversarial evidence for exact TensorView boundary values and checked arithmetic."""

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import TensorShape
from kamerton_canonical.data_type import (
    DataTypeError,
    ElementDType,
    NormalizedLayoutTransform,
    StorageIdentity,
    TensorView,
    admit_numpy_tensor_view,
    checked_byte_count,
    identity_transform,
)
from kamerton_canonical.data_type import numpy_tensor_view as numpy_tensor_view_module

_UINT64_MAXIMUM = 0xFFFF_FFFF_FFFF_FFFF


class _ForeignInteger(int):
    pass


class _ForeignString(str):
    pass


class _NumPyArraySubclass(np.ndarray):
    pass


class _HostileNumPyArraySubclass(_NumPyArraySubclass):
    def __getattribute__(self, name: str) -> object:
        if name == "base":
            raise AssertionError("subclass base metadata must not be consumed")
        return cast(object, super().__getattribute__(name))


class _HostilePythonBufferProvider:
    def __init__(self) -> None:
        object.__setattr__(self, "storage", bytearray(4 * np.dtype(np.float32).itemsize))
        object.__setattr__(self, "buffer_calls", 0)
        object.__setattr__(self, "base_reads", 0)
        object.__setattr__(self, "class_reads", 0)

    def __buffer__(self, flags: int) -> memoryview:
        del flags
        calls = cast(int, object.__getattribute__(self, "buffer_calls"))
        object.__setattr__(self, "buffer_calls", calls + 1)
        storage = cast(bytearray, object.__getattribute__(self, "storage"))
        return memoryview(storage)

    def __getattribute__(self, name: str) -> object:
        if name == "base":
            reads = cast(int, object.__getattribute__(self, "base_reads"))
            object.__setattr__(self, "base_reads", reads + 1)
            raise AssertionError("custom buffer base metadata must not be consumed")
        if name == "__class__":
            reads = cast(int, object.__getattribute__(self, "class_reads"))
            object.__setattr__(self, "class_reads", reads + 1)
            raise AssertionError("custom buffer class metadata must not be consumed")
        return object.__getattribute__(self, name)


def _semantic_view(
    *,
    strides_elements: tuple[int, ...] = (2, 1),
    storage_offset_elements: int = 0,
    axis_order: tuple[int, ...] = (0, 1),
    transform: NormalizedLayoutTransform | None = None,
) -> TensorView:
    return TensorView(
        shape=TensorShape((2, 2)),
        strides_elements=strides_elements,
        storage_offset_elements=storage_offset_elements,
        storage_extent_elements=4,
        storage_identity=StorageIdentity("allocation:test"),
        axis_order=axis_order,
        transform=identity_transform(2) if transform is None else transform,
        element_dtype=ElementDType.BINARY32,
    )


class WhenNativeArraysCrossTheAuthenticatedBoundary:
    def should_refuse_an_ndarray_subclass(self) -> None:
        # Given: valid storage carried by a subclass with overridable array behavior
        subclass_value = np.arange(4, dtype=np.float32).view(_NumPyArraySubclass)

        # When: it crosses native-array admission
        # Then: the exact ndarray boundary refuses the subclass
        with pytest.raises(DataTypeError, match="exact NumPy ndarray"):
            admit_numpy_tensor_view(subclass_value, ElementDType.BINARY32)

    def should_refuse_an_exact_array_facade_over_subclass_owned_storage(self) -> None:
        # Given: an exact ndarray whose immediate base is a hostile ndarray subclass
        subclass_value = np.arange(4, dtype=np.float32).view(_HostileNumPyArraySubclass)
        exact_facade = subclass_value[:].view(np.ndarray)
        assert type(exact_facade) is np.ndarray
        assert isinstance(exact_facade.base, _HostileNumPyArraySubclass)

        # When: admission traverses the native allocation-owner chain
        # Then: it refuses before asking the hostile base for any metadata
        with pytest.raises(DataTypeError, match="unsupported terminal owner"):
            admit_numpy_tensor_view(exact_facade, ElementDType.BINARY32)

    def should_refuse_a_memoryview_wrapper_over_a_hidden_array_subclass(self) -> None:
        # Given: exact wrappers hide a hostile ndarray subclass two ancestry edges below input
        subclass_value = np.arange(4, dtype=np.float32).view(_HostileNumPyArraySubclass)
        exact_facade = subclass_value[:].view(np.ndarray)
        wrapped = memoryview(exact_facade)
        exact_array = np.frombuffer(wrapped, dtype=np.float32)
        assert type(exact_array) is np.ndarray
        exact_base = cast(object, exact_array.base)
        assert type(exact_base) is memoryview
        assert type(cast(memoryview, exact_base).obj) is np.ndarray

        # When: admission proves the complete retained storage ancestry
        # Then: it reaches and refuses the subclass without consuming subclass metadata
        with pytest.raises(DataTypeError, match="unsupported terminal owner"):
            admit_numpy_tensor_view(exact_array, ElementDType.BINARY32)

    def should_preserve_root_bounds_through_exact_memoryview_wrappers(self) -> None:
        # Given: an exact offset view wrapped through memoryview and a second exact ndarray
        allocation = np.arange(6, dtype=np.float32)
        offset_facade = allocation[1:5]
        exact_array = np.frombuffer(memoryview(offset_facade), dtype=np.float32)

        # When: the complete supported ancestry is admitted
        root = admit_numpy_tensor_view(allocation, ElementDType.BINARY32)
        admitted = admit_numpy_tensor_view(exact_array, ElementDType.BINARY32)

        # Then: identity, offset, and extent remain bound to the root allocation
        assert admitted.descriptor.storage_identity == root.descriptor.storage_identity
        assert admitted.descriptor.storage_offset_elements == 1
        assert admitted.descriptor.storage_extent_elements == int(allocation.size)

    def should_refuse_a_memoryview_subset_of_builtin_storage(self) -> None:
        # Given: a contiguous memoryview covers only a strict subset of built-in storage
        storage = bytearray(6 * np.dtype(np.float32).itemsize)
        subset = memoryview(storage)[4:20]
        exact_array = np.frombuffer(subset, dtype=np.float32)

        # When: the subset crosses native-array admission
        # Then: admission refuses instead of rebasing its pointer to zero
        with pytest.raises(DataTypeError, match="memoryview requires forbidden pointer rebasing"):
            admit_numpy_tensor_view(exact_array, ElementDType.BINARY32)

    def should_refuse_a_custom_buffer_owner_without_invoking_it_during_admission(self) -> None:
        # Given: NumPy created an exact ndarray by invoking a hostile Python buffer provider once
        provider = _HostilePythonBufferProvider()
        exact_array = np.frombuffer(provider, dtype=np.float32)
        object.__setattr__(provider, "buffer_calls", 0)
        object.__setattr__(provider, "base_reads", 0)
        object.__setattr__(provider, "class_reads", 0)

        # When: the exact array crosses native-array admission
        # Then: its unsupported owner is refused without another buffer call or generic base read
        with pytest.raises(DataTypeError, match="unsupported terminal owner"):
            admit_numpy_tensor_view(exact_array, ElementDType.BINARY32)
        assert object.__getattribute__(provider, "buffer_calls") == 0
        assert object.__getattribute__(provider, "base_reads") == 0
        assert object.__getattribute__(provider, "class_reads") == 0

    @pytest.mark.parametrize(
        "select_view",
        (
            pytest.param(np.transpose, id="transposed"),
            pytest.param(
                lambda source: source.reshape(-1)[3:15].reshape(2, 6),
                id="offset-contiguous",
            ),
            pytest.param(lambda source: source[::2, ::2], id="strided"),
        ),
    )
    def should_publish_an_exact_read_only_zero_copy_borrow_for_every_view_class(
        self,
        select_view: Callable[[NDArray[np.float32]], NDArray[np.float32]],
    ) -> None:
        # Given: one admitted nontrivial native layout over a writable allocation
        source = np.arange(24, dtype=np.float32).reshape(4, 6)
        view = select_view(source)

        # When: admission publishes its bounded read-only borrow
        borrowed = admit_numpy_tensor_view(view, ElementDType.BINARY32).borrowed_values

        # Then: no hidden copy or descriptor-divorcing layout change occurred
        assert type(borrowed) is np.ndarray
        assert borrowed.shape == view.shape
        assert borrowed.strides == view.strides
        assert borrowed.dtype == view.dtype
        assert np.shares_memory(view, borrowed)
        assert not borrowed.flags.writeable

    def should_refuse_a_hidden_copy_in_the_published_read_only_borrow(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a mutated NumPy projection returns matching read-only metadata on fresh storage
        source = np.arange(4, dtype=np.float32).reshape(2, 2)
        original_asarray = np.asarray

        def hidden_copy(value: object) -> NDArray[np.generic]:
            copied = original_asarray(value).copy(order="K")
            copied.flags.writeable = False
            return copied

        monkeypatch.setattr(np, "asarray", hidden_copy)

        # When: admission projects the read-only borrow
        # Then: it detects the copy before publishing descriptor-divorced values
        with pytest.raises(DataTypeError, match="exact zero-copy layout"):
            admit_numpy_tensor_view(source, ElementDType.BINARY32)


class WhenSemanticTensorValuesCrossAuthenticatedBoundaries:
    @pytest.mark.parametrize(
        ("construct", "message"),
        (
            pytest.param(
                lambda: _semantic_view(strides_elements=(2, _ForeignInteger(1))),
                "positive unsigned",
                id="integer-subclass-stride",
            ),
            pytest.param(
                lambda: _semantic_view(storage_offset_elements=_ForeignInteger(0)),
                "unsigned 64-bit",
                id="integer-subclass-offset",
            ),
            pytest.param(
                lambda: _semantic_view(axis_order=(_ForeignInteger(0), 1)),
                "integer axes",
                id="integer-subclass-axis",
            ),
            pytest.param(
                lambda: _semantic_view(
                    transform=NormalizedLayoutTransform(
                        source_axis_for_logical_axis=(0, 1),
                        step_elements=(1, _ForeignInteger(1)),
                    )
                ),
                "positive unsigned",
                id="integer-subclass-transform-step",
            ),
            pytest.param(
                lambda: identity_transform(_ForeignInteger(2)),
                "transform rank",
                id="integer-subclass-transform-rank",
            ),
            pytest.param(
                lambda: StorageIdentity(_ForeignString("allocation:test")),
                "printable token",
                id="string-subclass-storage-identity",
            ),
        ),
    )
    def should_refuse_primitive_subclasses(
        self, construct: Callable[[], object], message: str
    ) -> None:
        # Given: one otherwise-valid value containing a built-in primitive subclass

        # When: the value crosses its semantic boundary
        # Then: validation refuses overridden primitive behavior
        with pytest.raises(DataTypeError, match=message):
            construct()

    def should_use_fp64_and_refuse_the_f64_shorthand(self) -> None:
        # Given: the protected dtype spelling and its arithmetic shorthand

        # When: binary64 identity is inspected and the shorthand is parsed
        # Then: only the exact contract spelling is admitted
        assert ElementDType.BINARY64.value == "fp64"
        with pytest.raises(ValueError):
            ElementDType("f64")

    def should_require_keywords_for_multi_field_records(self) -> None:
        # Given: positional call shapes for both multi-field descriptor records
        transform_constructor = cast(Callable[..., object], NormalizedLayoutTransform)
        tensor_view_constructor = cast(Callable[..., object], TensorView)
        descriptor = _semantic_view()

        # When: field names are omitted
        # Then: both boundaries refuse ambiguous positional construction
        with pytest.raises(TypeError):
            transform_constructor((0, 1), (1, 1))
        with pytest.raises(TypeError):
            tensor_view_constructor(
                descriptor.shape,
                descriptor.strides_elements,
                descriptor.storage_offset_elements,
                descriptor.storage_extent_elements,
                descriptor.storage_identity,
                descriptor.axis_order,
                descriptor.transform,
                descriptor.element_dtype,
            )


class WhenTensorViewArithmeticApproachesUnsignedLimits:
    def should_refuse_a_normalized_transform_stride_product_overflow(self) -> None:
        # Given: a deliberately forged shape whose dimension product exceeds u64
        forged_shape = object.__new__(TensorShape)
        object.__setattr__(forged_shape, "dimensions", (_UINT64_MAXIMUM, 2))
        object.__setattr__(forged_shape, "checked_element_count", _UINT64_MAXIMUM)

        # When: native transform admission derives packed strides
        # Then: checked multiplication refuses instead of widening the host integer
        with pytest.raises(DataTypeError, match="normalized transform packed stride"):
            numpy_tensor_view_module._normalized_transform(
                forged_shape,
                (_UINT64_MAXIMUM, 1),
                (0, 1),
            )

    @pytest.mark.parametrize(
        ("element_count", "bytes_per_element"),
        (
            pytest.param(_ForeignInteger(6), 4, id="count-subclass"),
            pytest.param(6, _ForeignInteger(4), id="width-subclass"),
        ),
    )
    def should_refuse_primitive_subclasses_in_byte_count_arithmetic(
        self, element_count: int, bytes_per_element: int
    ) -> None:
        # Given: a numeric subclass in one authenticated arithmetic input

        # When: byte-count derivation validates its operands
        # Then: only exact built-in integers are admitted
        with pytest.raises(DataTypeError, match="unsigned 64-bit"):
            checked_byte_count(element_count, bytes_per_element)
