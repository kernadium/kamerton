"""Given/When/Then contracts for the Torch storage backend's admission and binding refusals.

The Torch backend admits exact strided allocations as TensorViews, authenticates detached
descriptors against live storage and binds payload bytes into fresh device storage. These tests
use CPU tensors (storage mechanics are device-independent) and assert each refusal code or
message; the one device-only operation is asserted to refuse on a CPU binding.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.data_type.layout import (
    NormalizedLayoutTransform,
    TensorViewError,
    TensorViewErrorCode,
)
from kamerton_triton.data_type.tensor_view import TensorView

_FORGED: Any = ("forged",)


def _view(shape: tuple[int, ...] = (2, 3)) -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.zeros(shape))


class WhenATensorIsAdmitted:
    @pytest.mark.parametrize(
        ("tensor", "code"),
        (
            pytest.param(
                torch.zeros(3, dtype=torch.uint8)[:2].view(torch.uint16),
                TensorViewErrorCode.STORAGE_EXTENT_OUT_OF_RANGE,
                id="odd-byte-storage",
            ),
            pytest.param(
                torch.empty(0), TensorViewErrorCode.STORAGE_EXTENT_OUT_OF_RANGE, id="empty-storage"
            ),
            pytest.param(
                torch.zeros(2).to_sparse(),
                TensorViewErrorCode.UNSUPPORTED_TENSOR_LAYOUT,
                id="sparse",
            ),
            pytest.param(
                torch.zeros(2, dtype=torch.complex64).conj(),
                TensorViewErrorCode.UNSUPPORTED_TENSOR_TRANSFORM,
                id="lazy-conjugate",
            ),
            pytest.param(
                torch.zeros(2, dtype=torch.int32),
                TensorViewErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
                id="int32",
            ),
            pytest.param(
                torch.zeros(4)[1:], TensorViewErrorCode.STRIDES_MISMATCH, id="offset-result"
            ),
        ),
    )
    def should_refuse_storage_outside_the_admitted_layouts(
        self, tensor: torch.Tensor, code: TensorViewErrorCode
    ) -> None:
        # Given: a tensor whose storage, layout, transform or dtype is outside admission
        candidate = tensor

        # When: it is admitted as a fresh canonical result
        with pytest.raises(TensorViewError) as refused:
            torch_backend.admit_contiguous_tensor(candidate)

        # Then: the refusal carries the stable layout code
        assert refused.value.code is code


class WhenADescriptorIsAuthenticated:
    @pytest.mark.parametrize(
        ("pair", "code"),
        (
            pytest.param(
                lambda: (torch.zeros(3, 2).transpose(0, 1), torch.zeros(2, 3)),
                TensorViewErrorCode.STRIDES_MISMATCH,
                id="transposed-strides",
            ),
            pytest.param(
                lambda: _offset_pair(torch.zeros(5)),
                TensorViewErrorCode.STORAGE_OFFSET_MISMATCH,
                id="other-offset",
            ),
            pytest.param(
                lambda: _reinterpreted_pair(torch.zeros(2)),
                TensorViewErrorCode.ELEMENT_DTYPE_MISMATCH,
                id="reinterpreted-dtype",
            ),
        ),
    )
    def should_refuse_a_live_tensor_that_differs_from_its_descriptor(
        self, pair: Callable[[], tuple[torch.Tensor, torch.Tensor]], code: TensorViewErrorCode
    ) -> None:
        # Given: a descriptor captured from one tensor and a live tensor that differs in one field
        captured, live = pair()
        descriptor = torch_backend.capture_descriptor(
            captured, NormalizedLayoutTransform.identity(captured.dim())
        )

        # When: the descriptor is authenticated against the live tensor
        with pytest.raises(TensorViewError) as refused:
            torch_backend.authenticate_tensor(live, descriptor)

        # Then: the differing field is named by its stable code
        assert refused.value.code is code

    def should_refuse_a_descriptor_that_is_not_exact(self) -> None:
        # Given: a live tensor and a forged descriptor value
        tensor = torch.zeros(2)

        # When: the forged descriptor is authenticated
        with pytest.raises(TypeError) as refused:
            torch_backend.authenticate_tensor(tensor, _FORGED)

        # Then: the descriptor type is refused before any field is compared
        assert str(refused.value) == "descriptor must be an exact TensorViewDescriptor"


def _offset_pair(storage: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return storage[1:], storage[:-1]


def _reinterpreted_pair(storage: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return storage, storage.view(torch.uint32)


class WhenAViewIsBorrowed:
    def should_transpose_a_rank_two_view_over_the_same_storage(self) -> None:
        # Given: one admitted 2x3 view
        view = _view()

        # When: it is transposed
        transposed = torch_backend.transpose_rank_two(view)

        # Then: the transposed view borrows the same storage with swapped layout provenance
        assert (
            transposed.descriptor.shape_dimensions,
            transposed.descriptor.strides_elements,
            transposed.descriptor.transform,
            transposed.descriptor.storage_identity == view.descriptor.storage_identity,
        ) == ((3, 2), (1, 3), NormalizedLayoutTransform((1, 0), (1, 1)), True)

    def should_count_in_place_mutations_of_the_borrowed_storage(self) -> None:
        # Given: one admitted view and its current mutation epoch
        view = _view()
        before = torch_backend.mutation_version(view)

        # When: the borrowed tensor is mutated in place
        torch_backend.logical_tensor(view).add_(1.0)

        # Then: the epoch advances by exactly one
        assert torch_backend.mutation_version(view) == before + 1

    @pytest.mark.parametrize(
        ("action", "message"),
        (
            pytest.param(
                lambda: torch_backend.transpose_rank_two(_view((6,))),
                "rank-two transpose requires an exact rank-two TensorView",
                id="rank-one-transpose",
            ),
            pytest.param(
                lambda: torch_backend.reauthenticate_view(_FORGED),
                "view binding must remain an exact TensorView",
                id="forged-reauthentication",
            ),
            pytest.param(
                lambda: torch_backend.mutation_version(_FORGED),
                "mutation tracking requires an exact TensorView",
                id="forged-mutation-tracking",
            ),
            pytest.param(
                lambda: torch_backend.iter_tensor_payload_bits(_FORGED),
                "finite validation requires an exact admitted TensorView",
                id="forged-payload-bits",
            ),
            pytest.param(
                lambda: torch_backend.bind_index_metadata(_FORGED, (1,)),
                "layout metadata requires an exact TensorView",
                id="forged-metadata-view",
            ),
            pytest.param(
                lambda: torch_backend.bind_index_metadata(_view(), ()),
                "layout metadata must be a nonempty tuple of exact integers",
                id="empty-metadata",
            ),
            pytest.param(
                lambda: torch_backend.bind_index_metadata(_view(), cast(Any, (1.0,))),
                "layout metadata must be a nonempty tuple of exact integers",
                id="float-metadata",
            ),
            pytest.param(
                lambda: torch_backend.bind_activity_flags(_FORGED, b"\x01"),
                "cohort activity requires an exact TensorView",
                id="forged-activity-view",
            ),
            pytest.param(
                lambda: torch_backend.bind_activity_flags(_view(), b""),
                "cohort activity must be nonempty bytes",
                id="empty-activity",
            ),
            pytest.param(
                lambda: torch_backend.bind_activity_flags(_view(), cast(Any, (1, 0))),
                "cohort activity must be nonempty bytes",
                id="activity-as-integers",
            ),
        ),
    )
    def should_refuse_a_forged_or_misshaped_view(
        self, action: Callable[[], object], message: str
    ) -> None:
        # Given: an operation over a forged view or misshaped metadata
        operation = action

        # When: the operation runs
        with pytest.raises(TypeError) as refused:
            operation()

        # Then: the view or metadata type is refused
        assert str(refused.value) == message

    def should_refuse_device_completion_on_a_cpu_binding(self) -> None:
        # Given: one admitted view on the CPU
        view = _view()

        # When: the current device stream is synchronized for it
        with pytest.raises(RuntimeError) as refused:
            torch_backend.synchronize_current_stream(view)

        # Then: completion is refused because no executable GPU holds the binding
        assert str(refused.value) == "device completion requires an executable GPU"


class WhenPayloadStorageIsBound:
    @pytest.mark.parametrize(
        ("action", "error", "message"),
        (
            pytest.param(
                lambda: torch_backend.allocate_tensor(_view(), (2, 0), ElementDataType.FP32),
                TypeError,
                "allocation shape must contain positive integer dimensions",
                id="zero-dimension",
            ),
            pytest.param(
                lambda: torch_backend.allocate_tensor(_view(), (2,), _FORGED),
                TypeError,
                "allocation dtype must be an exact ElementDataType",
                id="forged-dtype",
            ),
            pytest.param(
                lambda: torch_backend.bind_fp32_payload_bytes(_FORGED, (2,), bytes(8)),
                TypeError,
                "parameter device anchor must be an exact TensorView",
                id="forged-anchor",
            ),
            pytest.param(
                lambda: torch_backend.bind_fp32_payload_bytes(_view(), (0,), b""),
                TypeError,
                "parameter shape must contain positive integer dimensions",
                id="empty-parameter",
            ),
            pytest.param(
                lambda: torch_backend.bind_fp32_payload_bytes(_view(), (2,), _FORGED),
                TypeError,
                "parameter payload must be exact immutable bytes",
                id="forged-payload",
            ),
            pytest.param(
                lambda: torch_backend.bind_fp32_payload_bytes(_view(), (2,), bytes(7)),
                ValueError,
                "parameter payload extent differs from its shape",
                id="short-parameter-payload",
            ),
            pytest.param(
                lambda: torch_backend.bind_payload_bytes(
                    _view(), (2,), ElementDataType.BF16, bytes(3)
                ),
                ValueError,
                "payload byte extent differs from its shape and element dtype",
                id="short-bf16-payload",
            ),
            pytest.param(
                lambda: torch_backend.unsigned_storage_view(torch.zeros(2), _FORGED),
                TypeError,
                "bit-storage dtype must be an exact ElementDataType",
                id="forged-bit-dtype",
            ),
            pytest.param(
                lambda: torch_backend.unsigned_storage_view(
                    torch.zeros(2, dtype=torch.float16), ElementDataType.FP16
                ),
                ValueError,
                "bit-storage view supports only fp32, bfloat16, and uint8 destinations",
                id="fp16-bits",
            ),
            pytest.param(
                lambda: torch_backend.unsigned_storage_view(torch.zeros(2), ElementDataType.BF16),
                ValueError,
                "bit-storage tensor dtype differs from its semantic destination",
                id="fp32-as-bf16-bits",
            ),
        ),
    )
    def should_refuse_a_binding_outside_its_shape_or_dtype(
        self, action: Callable[[], object], error: type[Exception], message: str
    ) -> None:
        # Given: a binding request with one malformed shape, dtype or payload
        operation = action

        # When: the binding is attempted
        with pytest.raises(error) as refused:
            operation()

        # Then: the exact rule is refused before any storage is written
        assert str(refused.value) == message

    def should_bind_exact_bfloat16_bits_into_fresh_storage(self) -> None:
        # Given: an admitted anchor and the little-endian bits of bfloat16 1.0 and -2.0
        anchor = _view()
        payload = bytes((0x80, 0x3F, 0x00, 0xC0))

        # When: the bits are bound into fresh storage and read back as unsigned storage bits
        bound = torch_backend.bind_payload_bytes(anchor, (2,), ElementDataType.BF16, payload)
        bits = torch_backend.unsigned_storage_view(bound, ElementDataType.BF16)

        # Then: the fresh tensor holds exactly those values and bits
        assert (bound.dtype, bound.tolist(), bits.tolist()) == (
            torch.bfloat16,
            [1.0, -2.0],
            [0x3F80, 0xC000],
        )
