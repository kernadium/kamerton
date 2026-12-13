"""Given/When/Then refusals for detached TensorView descriptors and layout transforms."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    NormalizedLayoutTransform,
    StorageIdentity,
    TensorView,
    TensorViewDescriptor,
    TensorViewError,
    TensorViewErrorCode,
)
from kamerton_triton.data_type.tensor_view import _admit_backend_binding

_RANK_MESSAGE = "tensor rank must be in [0, 8]"
_VECTOR_RANK_MESSAGE = "all TensorView descriptor vectors must have exactly rank entries"
_TRANSFORM_VECTOR_MESSAGE = "layout transform vectors must be equal-rank immutable tuples"


def _row_major_tensor() -> torch.Tensor:
    return torch.arange(6, dtype=torch.float32).reshape(2, 3)


def _descriptor() -> TensorViewDescriptor:
    """Capture the valid [2, 3] row-major fp32 descriptor every refusal starts from."""

    return torch_backend.capture_descriptor(
        _row_major_tensor(),
        NormalizedLayoutTransform.identity(2),
    )


class WhenOneDescriptorFieldLeavesItsDomain:
    @pytest.mark.parametrize(
        ("changes", "code", "message"),
        (
            pytest.param(
                {"rank": 9},
                TensorViewErrorCode.RANK_OUT_OF_RANGE,
                _RANK_MESSAGE,
                id="rank-nine",
            ),
            pytest.param(
                {"storage_identity": object()},
                TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH,
                "storage identity must be captured by TensorView admission",
                id="foreign-storage-identity",
            ),
            pytest.param(
                {"transform": (0, 1)},
                TensorViewErrorCode.INVALID_TRANSFORM,
                "transform must be a NormalizedLayoutTransform",
                id="untyped-transform",
            ),
            pytest.param(
                {"element_dtype": "fp32"},
                TensorViewErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
                "element dtype must be a closed ElementDataType value",
                id="identifier-string-dtype",
            ),
            pytest.param(
                {"shape_dimensions": [2, 3]},
                TensorViewErrorCode.DESCRIPTOR_RANK_MISMATCH,
                _VECTOR_RANK_MESSAGE,
                id="mutable-shape-vector",
            ),
            pytest.param(
                {"strides_elements": (3,)},
                TensorViewErrorCode.DESCRIPTOR_RANK_MISMATCH,
                _VECTOR_RANK_MESSAGE,
                id="stride-vector-one-short",
            ),
            pytest.param(
                {"shape_dimensions": (0, 3)},
                TensorViewErrorCode.DIMENSION_OUT_OF_RANGE,
                "tensor dimensions must be positive unsigned-64 integers",
                id="zero-dimension",
            ),
            pytest.param(
                {"strides_elements": (3, 0)},
                TensorViewErrorCode.STRIDE_OUT_OF_RANGE,
                "tensor strides must be positive unsigned-64 element counts",
                id="zero-stride",
            ),
            pytest.param(
                {"storage_offset_elements": -1},
                TensorViewErrorCode.STORAGE_OFFSET_OUT_OF_RANGE,
                "storage offset must be an unsigned-64 element count",
                id="negative-offset",
            ),
            pytest.param(
                {"storage_extent_elements": 0},
                TensorViewErrorCode.STORAGE_EXTENT_OUT_OF_RANGE,
                "storage extent must be a positive unsigned-64 element count",
                id="empty-extent",
            ),
            pytest.param(
                {"axis_order": (0, 0)},
                TensorViewErrorCode.INVALID_AXIS_ORDER,
                "axis order must be an exact axis permutation",
                id="repeated-axis",
            ),
            pytest.param(
                {"axis_order": (1, 0)},
                TensorViewErrorCode.AXIS_ORDER_MISMATCH,
                "axis order must match deterministic slowest-to-fastest strides",
                id="reversed-axis-order",
            ),
            pytest.param(
                {"storage_extent_elements": 5},
                TensorViewErrorCode.OUT_OF_BOUNDS,
                "maximum addressed tensor element exceeds the storage extent",
                id="extent-one-element-short",
            ),
            pytest.param(
                {"storage_offset_elements": (1 << 64) - 1},
                TensorViewErrorCode.ADDRESS_OVERFLOW,
                "tensor address addition overflowed u64",
                id="offset-at-u64-maximum",
            ),
            pytest.param(
                {"shape_dimensions": (3, 3), "strides_elements": (1 << 63, 1)},
                TensorViewErrorCode.ADDRESS_OVERFLOW,
                "tensor address multiplication overflowed u64",
                id="axis-span-past-u64",
            ),
        ),
    )
    def should_refuse_with_the_code_of_the_violated_field(
        self,
        changes: dict[str, object],
        code: TensorViewErrorCode,
        message: str,
    ) -> None:
        # Given: a valid captured [2, 3] fp32 descriptor and one out-of-domain replacement
        descriptor = _descriptor()

        # When: the detached descriptor is rebuilt with the replacement
        with pytest.raises(TensorViewError) as error:
            replace(descriptor, **cast("dict[str, Any]", changes))

        # Then: construction refuses with the stable code and message of the violated field
        assert error.value.code is code
        assert str(error.value) == message


class WhenALayoutTransformIsMalformed:
    @pytest.mark.parametrize(
        ("source_axes", "steps", "message"),
        (
            pytest.param([0], (1,), _TRANSFORM_VECTOR_MESSAGE, id="mutable-axis-vector"),
            pytest.param((0,), (1, 1), _TRANSFORM_VECTOR_MESSAGE, id="unequal-vector-ranks"),
            pytest.param(
                (0, 1, 2, 3, 4, 5, 6, 7, 8),
                (1, 1, 1, 1, 1, 1, 1, 1, 1),
                _TRANSFORM_VECTOR_MESSAGE,
                id="rank-nine",
            ),
            pytest.param(
                (0, 0),
                (1, 1),
                "source axes must be an exact axis permutation",
                id="repeated-source-axis",
            ),
            pytest.param(
                (0, 1),
                (1, 0),
                "layout transform steps must be positive unsigned-64 integers",
                id="zero-step",
            ),
        ),
    )
    def should_refuse_as_an_invalid_transform(
        self,
        source_axes: object,
        steps: object,
        message: str,
    ) -> None:
        # Given: one transform vector pair outside the normalized permutation-and-step domain
        axes_vector = cast("tuple[int, ...]", source_axes)
        step_vector = cast("tuple[int, ...]", steps)

        # When: the transform is constructed
        with pytest.raises(TensorViewError) as error:
            NormalizedLayoutTransform(axes_vector, step_vector)

        # Then: the transform refusal is typed and names the violated vector rule
        assert error.value.code is TensorViewErrorCode.INVALID_TRANSFORM
        assert str(error.value) == message

    def should_refuse_an_identity_transform_beyond_rank_eight(self) -> None:
        # Given: the first rank beyond the LAYOUT-001 maximum of eight
        rank = 9

        # When: the identity transform is requested for that rank
        with pytest.raises(TensorViewError) as error:
            NormalizedLayoutTransform.identity(rank)

        # Then: the rank refusal wins before any vector is built
        assert error.value.code is TensorViewErrorCode.RANK_OUT_OF_RANGE
        assert str(error.value) == _RANK_MESSAGE


class WhenOpaqueTensorViewPartsAreForged:
    def should_refuse_a_storage_identity_built_outside_admission(self) -> None:
        # Given: a backend allocation and a token that is not the admission token
        allocation = _row_major_tensor().untyped_storage()

        # When: a storage identity is constructed directly
        with pytest.raises(TypeError) as error:
            StorageIdentity(allocation, object())

        # Then: only TensorView admission can capture storage identity
        assert str(error.value) == "storage identities are created only by TensorView admission"

    def should_refuse_a_view_built_outside_admission(self) -> None:
        # Given: a valid descriptor, its tensor, and a token that is not the admission token
        tensor = _row_major_tensor()
        descriptor = _descriptor()

        # When: a TensorView is constructed directly
        with pytest.raises(TypeError) as error:
            TensorView(tensor, descriptor, object())

        # Then: construction outside authenticated admission is refused
        assert str(error.value) == "TensorViews are created only by authenticated admission"

    def should_refuse_admission_of_a_binding_without_an_exact_descriptor(self) -> None:
        # Given: a live tensor paired with a value that is not a TensorViewDescriptor
        tensor = _row_major_tensor()
        not_a_descriptor = cast("TensorViewDescriptor", (2, (2, 3)))

        # When: the adapter seals the binding behind the TensorView surface
        with pytest.raises(TypeError) as error:
            _admit_backend_binding(tensor, not_a_descriptor)

        # Then: the admission token alone never admits a non-descriptor
        assert str(error.value) == "descriptor must be an exact TensorViewDescriptor"

    def should_refuse_a_binding_borrow_without_the_adapter_token(self) -> None:
        # Given: one admitted view
        view = torch_backend.admit_tensor(
            _row_major_tensor(),
            NormalizedLayoutTransform.identity(2),
        )

        # When: its backend binding is requested with a token that is not the adapter's
        with pytest.raises(TypeError) as error:
            view._borrow_backend_binding(object())

        # Then: the binding stays adapter-internal
        assert str(error.value) == "TensorView backend bindings are adapter-internal"

    def should_refuse_a_logical_tensor_borrow_of_a_raw_framework_tensor(self) -> None:
        # Given: a raw framework tensor presented where an admitted TensorView is required
        raw_tensor = cast("TensorView", _row_major_tensor())

        # When: the adapter borrows its logical tensor
        with pytest.raises(TypeError) as error:
            torch_backend.logical_tensor(raw_tensor)

        # Then: only an exact admitted TensorView can lend its binding
        assert str(error.value) == "backend binding access requires an exact admitted TensorView"

    def should_render_a_storage_identity_without_its_backend_object(self) -> None:
        # Given: the storage identity captured for one admitted view
        identity = _descriptor().storage_identity

        # When: the identity is rendered
        rendered = repr(identity)

        # Then: the rendering discloses no backend allocation detail
        assert rendered == "StorageIdentity(..)"
