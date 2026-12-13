"""Given/When/Then contracts for the Torch optimizer device adapter's host-side guarantees.

``TorchOptimizerDeviceOperations`` materializes uniform views, downloads explicit checkpoint
state and uploads authenticated state; ``ParameterRegistrySource`` authenticates the engine
registry for the optimizer. Only the device boundary is replaced (the executable-device predicate
and current-stream completion; CPU tensors stand for device storage). Each test fixes one
published result or one refusal with its exact message and retained cause.
"""

from __future__ import annotations

import struct
from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import optimizer_device_adapter, torch_backend
from kamerton_triton._internal.optimizer_device_adapter import (
    TorchOptimizerDeviceOperations,
)
from kamerton_triton.configuration import TensorShape
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewError
from kamerton_triton.optimizer.errors import (
    OptimizerDeviceOperationError,
)
from kamerton_triton.optimizer.ports import (
    DownloadStateViewRequest,
    MaterializeUniformViewRequest,
    OptimizerStateTransferPurpose,
    UploadStateViewRequest,
)

_WORDS = struct.pack("<6I", 0x8000_0000, 1, 0x7F7F_FFFF, 0x0080_0000, 0x3F80_0000, 0xC0A0_0000)


class WhenOptimizerInputsAreReauthenticated:
    def should_refuse_stale_storage_before_device_addressing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: actual admitted storage resized after its shape descriptor was captured.
        view = _state_view()
        torch_backend.logical_tensor(view).resize_(3, 2)

        def forbid_addressing(*_views: TensorView) -> bool:
            raise AssertionError("stale input reached device addressing")

        monkeypatch.setattr(torch_backend, "requires_grad", forbid_addressing)
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", forbid_addressing)
        monkeypatch.setattr(torch_backend, "same_device", forbid_addressing)
        # When: optimizer input custody reauthenticates before consulting device predicates.
        with pytest.raises(TensorViewError) as refused:
            optimizer_device_adapter.authenticate_optimizer_input_views(
                ((view, TensorShape((2, 3)), ElementDataType.FP32),), "invalid optimizer input"
            )
        # Then: live storage metadata, not the cached descriptor, controls the refusal.
        assert "shape" in str(refused.value)


def _anchor() -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))


def _device_boundary(monkeypatch: pytest.MonkeyPatch, *, executable: bool = True) -> list[object]:
    completed: list[object] = []
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: executable)
    monkeypatch.setattr(torch_backend, "synchronize_current_stream", completed.append)
    return completed


def _uniform(dtype: ElementDataType, bits: int) -> MaterializeUniformViewRequest:
    shape = TensorShape((2, 3))
    return MaterializeUniformViewRequest(
        device_anchor=_anchor(),
        shape=shape,
        byte_extent=6 * dtype.byte_count,
        element_dtype=dtype,
        fill_storage_bits=bits,
    )


def _download(view: TensorView) -> DownloadStateViewRequest:
    return DownloadStateViewRequest(
        tensor_view=view,
        shape=TensorShape((2, 3)),
        byte_extent=24,
        element_dtype=ElementDataType.FP32,
        purpose="optimizer_state_checkpoint",
    )


def _upload(
    purpose: OptimizerStateTransferPurpose = "optimizer_state_checkpoint",
) -> UploadStateViewRequest:
    return UploadStateViewRequest(
        device_anchor=_anchor(),
        payload=_WORDS,
        shape=TensorShape((2, 3)),
        byte_extent=24,
        element_dtype=ElementDataType.FP32,
        purpose=purpose,
    )


def _state_view() -> TensorView:
    words = torch.tensor(struct.unpack("<6I", _WORDS), dtype=torch.uint32)
    return torch_backend.admit_contiguous_tensor(words.view(torch.float32).reshape(2, 3))


def _storage_words(view: TensorView, dtype: ElementDataType) -> list[int]:
    storage = torch_backend.unsigned_storage_view(torch_backend.logical_tensor(view), dtype)
    return [int(value) for value in storage.reshape(-1).tolist()]


class WhenAUniformViewIsMaterialized:
    @pytest.mark.parametrize(
        ("dtype", "bits"),
        (
            pytest.param(ElementDataType.FP32, 0x3F80_0000, id="fp32-one"),
            pytest.param(ElementDataType.BF16, 0x7F7F, id="bf16-largest-finite"),
            pytest.param(ElementDataType.UINT8, 0x7F, id="uint8-zero-scale-code"),
        ),
    )
    def should_publish_fresh_storage_holding_exactly_the_requested_bits(
        self, monkeypatch: pytest.MonkeyPatch, dtype: ElementDataType, bits: int
    ) -> None:
        # Given: one exact uniform-view request and a device boundary that completes streams
        completed = _device_boundary(monkeypatch)
        request = _uniform(dtype, bits)

        # When: the adapter materializes it
        receipt = TorchOptimizerDeviceOperations().materialize_fresh_uniform_view(request)

        # Then: every storage word holds the bits, in fresh storage, after one stream completion
        view = receipt.tensor_view
        assert _storage_words(view, dtype) == [bits] * 6
        assert view.descriptor.storage_identity != request.device_anchor.descriptor.storage_identity
        assert (receipt.completed, len(completed)) == (True, 1)


class WhenAUniformViewCannotBeMaterialized:
    def should_refuse_a_request_that_is_not_exact(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a device boundary and an object that is not the exact request type
        _device_boundary(monkeypatch)

        # When: the adapter is asked to materialize it
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().materialize_fresh_uniform_view(object())  # type: ignore[arg-type]  # negative control: exactness is checked at run time

        # Then: exactness is refused before any allocation
        assert str(refused.value) == "uniform-view request must be exact"

    def should_refuse_without_an_executable_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a device boundary that observes no executable GPU for the anchor
        completed = _device_boundary(monkeypatch, executable=False)

        # When: the adapter materializes an exact request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().materialize_fresh_uniform_view(
                _uniform(ElementDataType.FP32, 0)
            )

        # Then: materialization requires the executable device and nothing completed
        assert str(refused.value) == "optimizer state materialization requires an executable GPU"
        assert completed == []

    @pytest.mark.parametrize(
        "reuse_anchor",
        (
            pytest.param(False, id="foreign-shape"),
            pytest.param(True, id="anchor-storage-returned"),
        ),
    )
    def should_refuse_an_allocation_that_differs_from_the_request(
        self, monkeypatch: pytest.MonkeyPatch, reuse_anchor: bool
    ) -> None:
        # Given: an allocator that returns a foreign shape or the request's own anchor storage
        _device_boundary(monkeypatch)
        anchor = torch_backend.admit_contiguous_tensor(torch.zeros((2, 3), dtype=torch.float32))
        request = MaterializeUniformViewRequest(
            device_anchor=anchor,
            shape=TensorShape((2, 3)),
            byte_extent=24,
            element_dtype=ElementDataType.FP32,
            fill_storage_bits=0,
        )
        returned = torch_backend.logical_tensor(anchor) if reuse_anchor else torch.zeros((3, 2))
        monkeypatch.setattr(torch_backend, "allocate_tensor", lambda *_request: returned)

        # When: the adapter materializes the request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().materialize_fresh_uniform_view(request)

        # Then: the allocation is refused as differing from its exact request
        assert str(refused.value) == "optimizer device allocation differs from its exact request"

    def should_chain_an_allocation_failure_as_a_typed_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an allocator that fails in the backend
        _device_boundary(monkeypatch)

        def exhausted(*_request: object) -> torch.Tensor:
            raise MemoryError("synthetic device allocation failure")

        monkeypatch.setattr(torch_backend, "allocate_tensor", exhausted)

        # When: the adapter materializes the request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().materialize_fresh_uniform_view(
                _uniform(ElementDataType.UINT8, 1)
            )

        # Then: the failure is typed and retains the backend cause
        assert str(refused.value) == "optimizer device allocation/fill/completion failed"
        assert str(refused.value.__cause__) == "synthetic device allocation failure"


class WhenCheckpointStateIsDownloaded:
    def should_return_the_exact_storage_bytes_after_stream_completion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one resident fp32 state view holding edge words
        completed = _device_boundary(monkeypatch)
        request = _download(_state_view())

        # When: the adapter downloads it
        receipt = TorchOptimizerDeviceOperations().download_explicit_state_view(request)

        # Then: the payload is byte-identical to the resident words, after one completion
        assert (receipt.payload, receipt.completed, len(completed)) == (_WORDS, True, 1)

    def should_refuse_state_mutated_while_the_stream_completes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a stream completion during which the resident state is written in place
        _device_boundary(monkeypatch)
        view = _state_view()
        monkeypatch.setattr(
            torch_backend,
            "synchronize_current_stream",
            lambda anchor: torch_backend.logical_tensor(anchor).add_(1.0),
        )

        # When: the adapter downloads the view
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().download_explicit_state_view(_download(view))

        # Then: the mutation version check refuses the download
        assert str(refused.value) == "optimizer state changed during explicit checkpoint download"

    @pytest.mark.parametrize(
        ("executable", "request_builder", "message"),
        (
            pytest.param(
                False,
                lambda: _download(_state_view()),
                "optimizer state download requires an executable GPU",
                id="no-executable-device",
            ),
            pytest.param(
                True,
                lambda: DownloadStateViewRequest(
                    tensor_view=_state_view(),
                    shape=TensorShape((3, 2)),
                    byte_extent=24,
                    element_dtype=ElementDataType.FP32,
                    purpose="optimizer_state_checkpoint",
                ),
                "optimizer state download differs from its exact request",
                id="shape-other-than-the-view",
            ),
            pytest.param(
                True,
                lambda: DownloadStateViewRequest(
                    tensor_view=_state_view(),
                    shape=TensorShape((2, 3)),
                    byte_extent=12,
                    element_dtype=ElementDataType.BF16,
                    purpose="optimizer_state_checkpoint",
                ),
                "optimizer state download differs from its exact request",
                id="dtype-other-than-the-view",
            ),
            pytest.param(True, object, "download request must be exact", id="not-an-exact-request"),
        ),
    )
    def should_refuse_before_reading_any_byte(
        self,
        monkeypatch: pytest.MonkeyPatch,
        executable: bool,
        request_builder: Callable[[], object],
        message: str,
    ) -> None:
        # Given: a download request or boundary that breaks one rule
        completed = _device_boundary(monkeypatch, executable=executable)
        request = request_builder()

        # When: the adapter downloads it
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().download_explicit_state_view(request)  # type: ignore[arg-type]  # negative control: exactness is checked at run time

        # Then: the exact refusal is raised and no stream completion was requested
        assert (str(refused.value), completed) == (message, [])

    def should_chain_a_serialization_failure_as_a_typed_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a backend whose storage reinterpretation fails
        _device_boundary(monkeypatch)

        def failing(*_arguments: object) -> torch.Tensor:
            raise RuntimeError("synthetic storage reinterpretation failure")

        monkeypatch.setattr(torch_backend, "unsigned_storage_view", failing)

        # When: the adapter downloads an exact request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().download_explicit_state_view(_download(_state_view()))

        # Then: the failure is typed and retains the backend cause
        assert str(refused.value) == "optimizer state download/completion failed"
        assert str(refused.value.__cause__) == "synthetic storage reinterpretation failure"


class WhenAuthenticatedStateIsUploaded:
    @pytest.mark.parametrize(
        "purpose",
        (
            pytest.param("optimizer_state_checkpoint", id="checkpoint"),
            pytest.param("optimizer_reset_material", id="reset-material"),
        ),
    )
    def should_publish_a_fresh_view_holding_the_payload_bytes(
        self, monkeypatch: pytest.MonkeyPatch, purpose: OptimizerStateTransferPurpose
    ) -> None:
        # Given: one exact upload of six edge fp32 words for an admitted purpose
        completed = _device_boundary(monkeypatch)
        request = _upload(purpose)

        # When: the adapter uploads it
        receipt = TorchOptimizerDeviceOperations().upload_authenticated_state_view(request)

        # Then: the fresh view holds exactly the payload words after one stream completion
        words = list(struct.unpack("<6I", _WORDS))
        assert _storage_words(receipt.tensor_view, ElementDataType.FP32) == words
        assert (receipt.completed, len(completed)) == (True, 1)

    @pytest.mark.parametrize(
        ("executable", "bind", "message"),
        (
            pytest.param(
                False,
                None,
                "optimizer state upload requires an executable GPU",
                id="no-executable-device",
            ),
            pytest.param(
                True,
                lambda *_request: torch.zeros((3, 2), dtype=torch.float32),
                "optimizer state upload differs from its exact request",
                id="bound-shape-differs",
            ),
        ),
    )
    def should_refuse_an_upload_that_breaks_one_rule(
        self,
        monkeypatch: pytest.MonkeyPatch,
        executable: bool,
        bind: Callable[..., torch.Tensor] | None,
        message: str,
    ) -> None:
        # Given: a device boundary or byte binding that breaks one upload rule
        _device_boundary(monkeypatch, executable=executable)
        if bind is not None:
            monkeypatch.setattr(torch_backend, "bind_payload_bytes", bind)

        # When: the adapter uploads an exact request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().upload_authenticated_state_view(_upload())

        # Then: the exact refusal is raised
        assert str(refused.value) == message

    def should_refuse_a_request_that_is_not_exact(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a device boundary and an object that is not the exact upload request type
        _device_boundary(monkeypatch)

        # When: the adapter is asked to upload it
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().upload_authenticated_state_view(object())  # type: ignore[arg-type]  # negative control: exactness is checked at run time

        # Then: exactness is refused before any byte is bound
        assert str(refused.value) == "upload request must be exact"

    def should_chain_a_binding_failure_as_a_typed_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a byte binding that fails in the backend
        _device_boundary(monkeypatch)

        def failing(*_request: object) -> torch.Tensor:
            raise ValueError("synthetic payload binding failure")

        monkeypatch.setattr(torch_backend, "bind_payload_bytes", failing)

        # When: the adapter uploads an exact request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerDeviceOperations().upload_authenticated_state_view(_upload())

        # Then: the failure is typed and retains the backend cause
        assert str(refused.value) == "optimizer state upload/completion failed"
        assert str(refused.value.__cause__) == "synthetic payload binding failure"
