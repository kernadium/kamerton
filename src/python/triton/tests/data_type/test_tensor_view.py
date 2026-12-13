"""Given/When/Then tests for exact LAYOUT-001 TensorView admission."""

from __future__ import annotations

from dataclasses import fields, replace

import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
    TensorViewDescriptor,
    TensorViewError,
    TensorViewErrorCode,
)

_DESCRIPTOR_FIELDS = (
    "rank",
    "shape_dimensions",
    "strides_elements",
    "storage_offset_elements",
    "storage_extent_elements",
    "storage_identity",
    "axis_order",
    "transform",
    "element_dtype",
)


def _capture_error(action: object) -> TensorViewError:
    if not callable(action):
        raise TypeError("test action must be callable")
    try:
        action()
    except TensorViewError as error:
        return error
    raise AssertionError("expected TensorView admission to fail")


def _four_layout_views() -> dict[TensorViewClass, TensorView]:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    contiguous_tensor = torch.tensor(values, dtype=torch.float32).reshape(2, 3)
    transposed_tensor = (
        torch.tensor(
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
            dtype=torch.float32,
        )
        .reshape(3, 2)
        .transpose(0, 1)
    )
    offset_tensor = torch.tensor([99.0, *values], dtype=torch.float32)[1:].reshape(2, 3)
    strided_tensor = torch.tensor(
        [1.0, 99.0, 2.0, 99.0, 3.0, 99.0, 4.0, 99.0, 5.0, 99.0, 6.0, 99.0],
        dtype=torch.float32,
    ).reshape(2, 6)[:, ::2]
    return {
        TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR: torch_backend.admit_tensor(
            contiguous_tensor,
            NormalizedLayoutTransform.identity(2),
        ),
        TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET: torch_backend.admit_tensor(
            transposed_tensor,
            NormalizedLayoutTransform((1, 0), (1, 1)),
        ),
        TensorViewClass.OFFSET_CONTIGUOUS: torch_backend.admit_tensor(
            offset_tensor,
            NormalizedLayoutTransform.identity(2),
        ),
        TensorViewClass.STRIDED_NONCONTIGUOUS: torch_backend.admit_tensor(
            strided_tensor,
            NormalizedLayoutTransform((0, 1), (1, 2)),
        ),
    }


class WhenTensorViewProvenanceIsCaptured:
    def should_retain_exactly_nine_fields_when_a_strided_view_is_admitted(self) -> None:
        # Given: a positive-step strided tensor over a larger allocation
        tensor = torch.arange(12, dtype=torch.float32).reshape(2, 6)[:, ::2]
        transform = NormalizedLayoutTransform((0, 1), (1, 2))

        # When: its complete framework allocation and transform provenance are captured
        view = torch_backend.admit_tensor(tensor, transform)
        descriptor = view.descriptor

        # Then: the exact nine descriptor fields retain shape, strides, extent, and provenance
        assert tuple(field.name for field in fields(TensorViewDescriptor)) == _DESCRIPTOR_FIELDS
        assert descriptor.rank == 2
        assert descriptor.shape_dimensions == (2, 3)
        assert descriptor.strides_elements == (6, 2)
        assert descriptor.storage_offset_elements == 0
        assert descriptor.storage_extent_elements == 12
        assert descriptor.axis_order == (0, 1)
        assert descriptor.transform == transform
        assert descriptor.element_dtype is ElementDataType.FP32
        assert (
            descriptor.storage_identity
            == torch_backend.admit_tensor(tensor, transform).descriptor.storage_identity
        )
        assert torch_backend.logical_tensor(view) is tensor

    def should_classify_every_ordered_layout_class_when_four_valid_views_are_supplied(self) -> None:
        # Given: one valid live tensor and explicit provenance for each closed LAYOUT-001 class
        expected_classes = tuple(TensorViewClass)

        # When: all four descriptors are independently captured and admitted
        views = _four_layout_views()

        # Then: every descriptor enters exactly its expected ordered class with equal logical values
        assert tuple(views) == expected_classes
        assert tuple(view.view_class for view in views.values()) == expected_classes
        assert all(
            torch_backend.logical_tensor(view).tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
            for view in views.values()
        )
        offset_view = views[TensorViewClass.OFFSET_CONTIGUOUS]
        assert torch_backend.logical_tensor(offset_view).storage_offset() == 1


class WhenTensorViewCrossesTheBackendBoundary:
    def should_preserve_uint8_mapping_when_semantic_storage_is_allocated(self) -> None:
        # Given: one admitted device anchor and a semantic uint8 storage request
        anchor = torch_backend.admit_tensor(
            torch.empty((1,), dtype=torch.float32),
            NormalizedLayoutTransform.identity(1),
        )

        # When: the adapter allocates, admits, and maps the storage for a device launch
        tensor = torch_backend.allocate_tensor(anchor, (2, 3), ElementDataType.UINT8)
        view = torch_backend.admit_contiguous_tensor(tensor)
        launch_storage = torch_backend._kernel_storage_tensor(view)

        # Then: both mapping directions retain uint8, shape, allocation identity, and ownership
        assert tensor.dtype is torch.uint8
        assert view.descriptor.element_dtype is ElementDataType.UINT8
        assert view.descriptor.shape_dimensions == (2, 3)
        assert view.descriptor.storage_extent_elements == 6
        assert view.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert launch_storage.dtype is torch.uint8
        assert launch_storage.shape == (6,)
        assert launch_storage.untyped_storage() is tensor.untyped_storage()

    def should_not_expose_writable_storage_outside_the_admitted_logical_view(self) -> None:
        # Given: an offset logical tensor bracketed by sentinel elements in one allocation
        allocation = torch.tensor([101.0, 1.0, 2.0, 202.0], dtype=torch.float32)
        logical_tensor = allocation[1:3]

        # When: the Torch adapter admits the logical slice and its borrowed slice is mutated
        view = torch_backend.admit_tensor(
            logical_tensor,
            NormalizedLayoutTransform.identity(1),
        )
        torch_backend.logical_tensor(view).add_(10.0)

        # Then: the public dtype surface exposes no tensor handle and sentinels stay untouched
        assert not hasattr(view, "interop_tensor")
        assert not hasattr(view, "storage_interop_tensor")
        assert tuple(name for name in dir(view) if not name.startswith("_")) == (
            "descriptor",
            "view_class",
        )
        assert allocation.tolist() == [101.0, 11.0, 12.0, 202.0]


class WhenTensorViewAdmissionCannotAuthenticateTheDescriptor:
    def should_refuse_overlap_when_distinct_logical_indices_share_an_element(self) -> None:
        # Given: a framework as-strided view whose two varying axes overlap
        overlapping = torch.as_strided(torch.arange(4, dtype=torch.float32), (2, 2), (1, 1))

        # When: the deterministic conservative nonoverlap proof is applied
        error = _capture_error(
            lambda: torch_backend.admit_tensor(
                overlapping,
                NormalizedLayoutTransform.identity(2),
            )
        )

        # Then: overlap is rejected with its stable typed reason
        assert error.code is TensorViewErrorCode.OVERLAPPING_ELEMENTS

    def should_refuse_a_stale_extent_when_the_live_allocation_is_reauthenticated(self) -> None:
        # Given: a valid tensor descriptor whose declared complete allocation extent is stale
        tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        descriptor = torch_backend.capture_descriptor(
            tensor,
            NormalizedLayoutTransform.identity(2),
        )
        stale_descriptor = replace(
            descriptor,
            storage_extent_elements=descriptor.storage_extent_elements + 1,
        )

        # When: admission authenticates all detached fields against the live allocation
        error = _capture_error(lambda: torch_backend.authenticate_tensor(tensor, stale_descriptor))

        # Then: the complete-storage extent mismatch fails closed before use
        assert error.code is TensorViewErrorCode.STORAGE_EXTENT_MISMATCH


class WhenATransformStepContradictsItsAxisStride:
    def should_refuse_a_claimed_step_that_does_not_divide_the_axis_stride(self) -> None:
        # Given: contiguous [2,4] storage (strides 4,1) described as stepping its last axis by two
        contiguous = torch.arange(8, dtype=torch.float32).reshape(2, 4)

        # When: admission validates the transform against the captured strides
        error = _capture_error(
            lambda: torch_backend.admit_tensor(
                contiguous, NormalizedLayoutTransform((0, 1), (1, 2))
            )
        )

        # Then: the contradiction is a named refusal, not a strided-class claim over contiguous data
        assert error.code is TensorViewErrorCode.TRANSFORM_STRIDE_MISMATCH

    def should_admit_a_step_that_divides_its_axis_stride(self) -> None:
        # Given: a genuine positive-step slice of a [2,8] allocation (strides 8,2)
        stepped = torch.arange(16, dtype=torch.float32).reshape(2, 8)[:, ::2]

        # When: the same transform shape is admitted over the stepped strides
        view = torch_backend.admit_tensor(stepped, NormalizedLayoutTransform((0, 1), (1, 2)))

        # Then: the view is the positive-step class it claims
        assert view.view_class is TensorViewClass.STRIDED_NONCONTIGUOUS

    def should_not_constrain_the_step_of_a_unit_axis_that_cannot_vary(self) -> None:
        # Given: a [1,2] view whose unit axis carries an arbitrary framework stride of five
        unit = torch.as_strided(torch.arange(8, dtype=torch.float32), (1, 2), (5, 1))

        # When: a step of two is recorded on that unit axis
        view = torch_backend.admit_tensor(unit, NormalizedLayoutTransform((0, 1), (2, 1)))

        # Then: admission follows the nonoverlap proof in ignoring axes that cannot vary
        assert view.descriptor.shape_dimensions == (1, 2)
