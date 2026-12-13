"""Exact refusal-message controls for JAX fresh uniform-view and upload transfers."""

import struct
from collections.abc import Callable
from typing import Never, cast

import jax
import pytest

from kamerton_jax._internal import jax_backend, optimizer_device_adapter
from kamerton_jax._internal.optimizer_device_adapter import JaxOptimizerDeviceOperations
from kamerton_jax.configuration import TensorShape
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.optimizer.errors import OptimizerDeviceOperationError
from kamerton_jax.optimizer.ports import (
    DownloadStateViewRequest,
    MaterializeUniformViewRequest,
    UploadStateViewRequest,
)
from optimizer.state.optimizer_state_test_support import _fixture_view

type _TransferRequest = MaterializeUniformViewRequest | UploadStateViewRequest


def _materialize_request() -> MaterializeUniformViewRequest:
    anchor = _fixture_view((2, 2), ElementDataType.FP32)
    return MaterializeUniformViewRequest(
        device_anchor=anchor,
        shape=TensorShape((2, 2)),
        byte_extent=16,
        element_dtype=ElementDataType.FP32,
        fill_storage_bits=0,
    )


def _upload_request() -> UploadStateViewRequest:
    anchor = _fixture_view((2, 2), ElementDataType.FP32)
    payload = b"\x00" * 16
    return UploadStateViewRequest(
        device_anchor=anchor,
        payload=payload,
        shape=TensorShape((2, 2)),
        byte_extent=len(payload),
        element_dtype=ElementDataType.FP32,
        purpose="optimizer_state_checkpoint",
    )


def _invoke_transfer(operations: JaxOptimizerDeviceOperations, request: _TransferRequest) -> object:
    if isinstance(request, MaterializeUniformViewRequest):
        return operations.materialize_fresh_uniform_view(request)
    return operations.upload_authenticated_state_view(request)


def _invoke_foreign_materialize(operations: JaxOptimizerDeviceOperations) -> object:
    return operations.materialize_fresh_uniform_view(
        cast(MaterializeUniformViewRequest, _upload_request())
    )


def _invoke_foreign_upload(operations: JaxOptimizerDeviceOperations) -> object:
    return operations.upload_authenticated_state_view(
        cast(UploadStateViewRequest, _materialize_request())
    )


def _fail_transfer(_request: object) -> Never:
    raise RuntimeError("injected state-transfer fault")


class WhenOptimizerStateTransfersRefuseInvalidRequests:
    @pytest.mark.parametrize(
        ("invoke_foreign", "expected_message"),
        (
            pytest.param(
                _invoke_foreign_materialize,
                "uniform-view request must be exact",
                id="materialize_foreign_request",
            ),
            pytest.param(
                _invoke_foreign_upload,
                "upload request must be exact",
                id="upload_foreign_request",
            ),
        ),
    )
    def should_refuse_with_exact_message_when_request_type_is_foreign(
        self,
        invoke_foreign: Callable[[JaxOptimizerDeviceOperations], object],
        expected_message: str,
    ) -> None:
        # Given: a state-transfer port invoked with the opposite request type.
        operations = JaxOptimizerDeviceOperations()

        # When: the transfer operation authenticates its exact request class.
        with pytest.raises(OptimizerDeviceOperationError) as caught:
            invoke_foreign(operations)

        # Then: the exact request-type refusal message is raised.
        assert str(caught.value) == expected_message

    @pytest.mark.parametrize(
        ("build_request", "expected_message"),
        (
            pytest.param(
                _materialize_request,
                "optimizer state materialization requires an executable ROCm device",
                id="materialize_wrong_device",
            ),
            pytest.param(
                _upload_request,
                "optimizer state upload requires an executable ROCm device",
                id="upload_wrong_device",
            ),
        ),
    )
    def should_refuse_with_exact_message_when_anchor_is_not_on_selected_device(
        self,
        build_request: Callable[[], _TransferRequest],
        expected_message: str,
    ) -> None:
        # Given: a CPU anchor view while the default ROCm route is selected.
        operations = JaxOptimizerDeviceOperations()
        request = build_request()

        # When: the state-transfer port validates the anchor device.
        with pytest.raises(OptimizerDeviceOperationError) as caught:
            _invoke_transfer(operations, request)

        # Then: the exact device refusal message is raised.
        assert str(caught.value) == expected_message

    @pytest.mark.parametrize(
        ("build_request", "producer_attr", "fault_kind", "expected_message"),
        (
            pytest.param(
                _materialize_request,
                "_materialize_uniform_array",
                "alias",
                "optimizer device allocation differs from its exact request",
                id="materialize_aliasing_array",
            ),
            pytest.param(
                _upload_request,
                "_upload_array",
                "alias",
                "optimizer state upload differs from its exact request",
                id="upload_aliasing_array",
            ),
            pytest.param(
                _materialize_request,
                "_materialize_uniform_array",
                "runtime_error",
                "optimizer device allocation/fill/completion failed",
                id="materialize_runtime_error",
            ),
            pytest.param(
                _upload_request,
                "_upload_array",
                "runtime_error",
                "optimizer state upload/copy/completion failed",
                id="upload_runtime_error",
            ),
        ),
    )
    def should_refuse_with_exact_message_when_producer_aliases_or_fails(
        self,
        build_request: Callable[[], _TransferRequest],
        producer_attr: str,
        fault_kind: str,
        expected_message: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a transfer producer that aliases the anchor array or raises a runtime failure.
        operations = JaxOptimizerDeviceOperations()
        request = build_request()
        monkeypatch.setattr(jax_backend, "is_route_device", lambda _view: True)
        producer: Callable[[object], object] = (
            (lambda _request: jax_backend.logical_array(request.device_anchor))
            if fault_kind == "alias"
            else _fail_transfer
        )
        monkeypatch.setattr(optimizer_device_adapter, producer_attr, producer)

        # When: the transfer operation executes against the faulted producer seam.
        with pytest.raises(OptimizerDeviceOperationError) as caught:
            _invoke_transfer(operations, request)

        # Then: the exact refusal message for that failure mode is raised.
        assert str(caught.value) == expected_message

    def should_publish_fresh_views_when_state_transfers_succeed_on_route_device(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: valid uniform-view and upload requests admitted on the active route device.
        operations = JaxOptimizerDeviceOperations()
        materialize_request = _materialize_request()
        upload_request = _upload_request()
        monkeypatch.setattr(jax_backend, "is_route_device", lambda _view: True)

        # When: both state-transfer operations execute on the route device.
        materialized = operations.materialize_fresh_uniform_view(materialize_request)
        uploaded = operations.upload_authenticated_state_view(upload_request)

        # Then: both receipts complete with fresh non-aliasing views matching their requests.
        assert materialized.completed is True
        assert materialized.request is materialize_request
        assert materialized.tensor_view.descriptor.storage_identity != (
            materialize_request.device_anchor.descriptor.storage_identity
        )
        assert uploaded.completed is True
        assert uploaded.request_identity is upload_request.request_identity
        assert uploaded.tensor_view.descriptor.storage_identity != (
            upload_request.device_anchor.descriptor.storage_identity
        )

    @pytest.mark.parametrize(
        ("dtype", "fill_bits", "expected_payload"),
        (
            pytest.param(
                ElementDataType.FP32, 0x0000_0001, struct.pack("<I", 1) * 4, id="fp32-sub"
            ),
            pytest.param(
                ElementDataType.FP32, 0x8000_0000, struct.pack("<I", 0x8000_0000) * 4, id="fp32-nz"
            ),
            pytest.param(ElementDataType.BF16, 0x0001, struct.pack("<H", 1) * 4, id="bf16-sub"),
            pytest.param(ElementDataType.UINT8, 127, bytes([127]) * 4, id="uint8-127"),
        ),
    )
    def should_preserve_raw_bits_without_xla_jit_when_transferring_state_views(
        self,
        dtype: ElementDataType,
        fill_bits: int,
        expected_payload: bytes,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: state transfers on the active route with jax.jit forbidden (replay-safe).
        operations = JaxOptimizerDeviceOperations()
        anchor = _fixture_view((2, 2), ElementDataType.FP32)
        monkeypatch.setattr(jax_backend, "is_route_device", lambda _view: True)
        monkeypatch.setattr(
            jax,
            "jit",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected XLA jit")),
        )
        mat_req = MaterializeUniformViewRequest(
            device_anchor=anchor,
            shape=TensorShape((2, 2)),
            byte_extent=len(expected_payload),
            element_dtype=dtype,
            fill_storage_bits=fill_bits,
        )
        up_req = UploadStateViewRequest(
            device_anchor=anchor,
            payload=expected_payload,
            shape=TensorShape((2, 2)),
            byte_extent=len(expected_payload),
            element_dtype=dtype,
            purpose="optimizer_state_checkpoint",
        )

        # When: materializing, uploading, and downloading exact raw state storage.
        materialized = operations.materialize_fresh_uniform_view(mat_req)
        uploaded = operations.upload_authenticated_state_view(up_req)
        down_mat = operations.download_explicit_state_view(
            DownloadStateViewRequest(
                tensor_view=materialized.tensor_view,
                shape=TensorShape((2, 2)),
                byte_extent=len(expected_payload),
                element_dtype=dtype,
                purpose="optimizer_state_checkpoint",
            )
        )
        down_up = operations.download_explicit_state_view(
            DownloadStateViewRequest(
                tensor_view=uploaded.tensor_view,
                shape=TensorShape((2, 2)),
                byte_extent=len(expected_payload),
                element_dtype=dtype,
                purpose="optimizer_state_checkpoint",
            )
        )

        # Then: raw bits (including subnormals and -0.0) round-trip identically with no XLA JIT.
        assert down_mat.payload == expected_payload
        assert down_up.payload == expected_payload
