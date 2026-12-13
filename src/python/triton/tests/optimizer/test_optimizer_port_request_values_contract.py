"""Given/When/Then contracts for the optimizer's backend-free port requests and receipts.

The optimizer facade owns typed device-operation requests (materialize, download, upload),
parameter and gradient snapshots, and sealed completion receipts that only an engine adapter can
create. These tests construct each request with one malformed field, and each receipt outside
its adapter seal, and assert the exact refusal; completed receipts are shown to be immutable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
from typing import Any, cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    ParameterShapeDescriptor,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.optimizer.errors import (
    OptimizerDeviceOperationError,
    OptimizerParameterSourceError,
)
from kamerton_triton.optimizer.ports import (
    DownloadedStateViewReceipt,
    DownloadStateViewRequest,
    MaterializedUniformViewReceipt,
    MaterializeUniformViewRequest,
    OptimizerGradientSnapshot,
    OptimizerParameterBinding,
    OptimizerParameterSnapshot,
    UploadedStateViewReceipt,
    UploadStateViewRequest,
    _complete_download,
    _complete_uniform_view,
    _complete_upload,
)
from kamerton_triton.optimizer.reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramIdentity,
    ResetBinary32MomentsRequest,
    ResetBlockwiseQ8MomentsRequest,
    ResetParameterRequest,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration

_FORGED: Any = ("forged",)
_OWNER = object()


def _view() -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.zeros((2, 3), dtype=torch.float32))


def _descriptor() -> ParameterShapeDescriptor:
    return plan_parameter_shapes(admitted_graph_configuration().model_configuration)[0]


def _binding() -> OptimizerParameterBinding:
    return OptimizerParameterBinding(_descriptor(), _view())


def _uniform(**changes: object) -> MaterializeUniformViewRequest:
    fields: dict[str, Any] = {
        "device_anchor": _view(),
        "shape": TensorShape((2, 3)),
        "byte_extent": 6,
        "element_dtype": ElementDataType.UINT8,
        "fill_storage_bits": 255,
    }
    return MaterializeUniformViewRequest(**{**fields, **changes})


def _download(**changes: object) -> DownloadStateViewRequest:
    fields: dict[str, Any] = {
        "tensor_view": _view(),
        "shape": TensorShape((2, 3)),
        "byte_extent": 24,
        "element_dtype": ElementDataType.FP32,
        "purpose": "optimizer_state_checkpoint",
    }
    return DownloadStateViewRequest(**{**fields, **changes})


def _upload(**changes: object) -> UploadStateViewRequest:
    fields: dict[str, Any] = {
        "device_anchor": _view(),
        "payload": bytes(24),
        "shape": TensorShape((2, 3)),
        "byte_extent": 24,
        "element_dtype": ElementDataType.FP32,
        "purpose": "optimizer_reset_material",
    }
    return UploadStateViewRequest(**{**fields, **changes})


class WhenAPortValueIsConstructed:
    @pytest.mark.parametrize(
        ("build", "error", "message"),
        (
            pytest.param(
                lambda: OptimizerParameterBinding(_FORGED, _view()),
                OptimizerParameterSourceError,
                "parameter binding descriptor is not admitted",
                id="binding-forged-descriptor",
            ),
            pytest.param(
                lambda: OptimizerParameterBinding(_descriptor(), _FORGED),
                OptimizerParameterSourceError,
                "parameter binding view is not admitted",
                id="binding-forged-view",
            ),
            pytest.param(
                lambda: OptimizerParameterSnapshot(cast(Any, 7), ()),
                OptimizerParameterSourceError,
                "parameter generation identity must be text",
                id="snapshot-integer-generation",
            ),
            pytest.param(
                lambda: OptimizerParameterSnapshot("generation", cast(Any, [_binding()])),
                OptimizerParameterSourceError,
                "parameter bindings must be an immutable tuple",
                id="snapshot-list-bindings",
            ),
            pytest.param(
                lambda: OptimizerGradientSnapshot("a" * 64, "batch", cast(Any, 5), ()),
                OptimizerParameterSourceError,
                "gradient scope identities must be text",
                id="gradients-integer-generation",
            ),
            pytest.param(
                lambda: OptimizerGradientSnapshot("a" * 64, "batch", "generation", (_FORGED,)),
                OptimizerParameterSourceError,
                "gradient bindings must be an immutable tuple",
                id="gradients-forged-binding",
            ),
            pytest.param(
                lambda: _uniform(device_anchor=_FORGED),
                OptimizerDeviceOperationError,
                "device anchor must be an exact TensorView",
                id="uniform-forged-anchor",
            ),
            pytest.param(
                lambda: _uniform(shape=(2, 3)),
                OptimizerDeviceOperationError,
                "uniform-view shape must be an exact TensorShape",
                id="uniform-tuple-shape",
            ),
            pytest.param(
                lambda: _uniform(element_dtype=ElementDataType.FP16),
                OptimizerDeviceOperationError,
                "uniform-view dtype is outside ARCH-001",
                id="uniform-fp16",
            ),
            pytest.param(
                lambda: _uniform(byte_extent=7),
                OptimizerDeviceOperationError,
                "uniform-view byte extent differs from its shape",
                id="uniform-extent",
            ),
            pytest.param(
                lambda: _uniform(fill_storage_bits=256),
                OptimizerDeviceOperationError,
                "uniform-view fill bits exceed their storage width",
                id="uniform-fill-overflow",
            ),
            pytest.param(
                lambda: _download(tensor_view=_FORGED),
                OptimizerDeviceOperationError,
                "download source must be an exact TensorView",
                id="download-forged-view",
            ),
            pytest.param(
                lambda: _download(purpose="optimizer_reset_material"),
                OptimizerDeviceOperationError,
                "download purpose is outside ARCH-001",
                id="download-reset-purpose",
            ),
            pytest.param(
                lambda: _download(shape=(2, 3)),
                OptimizerDeviceOperationError,
                "download shape must be an exact TensorShape",
                id="download-tuple-shape",
            ),
            pytest.param(
                lambda: _download(element_dtype=ElementDataType.FP16, byte_extent=12),
                OptimizerDeviceOperationError,
                "download dtype is outside ARCH-001",
                id="download-fp16",
            ),
            pytest.param(
                lambda: _download(byte_extent=0),
                OptimizerDeviceOperationError,
                "download byte extent differs from its shape",
                id="download-zero-extent",
            ),
            pytest.param(
                lambda: _upload(device_anchor=_FORGED),
                OptimizerDeviceOperationError,
                "upload anchor must be an exact TensorView",
                id="upload-forged-anchor",
            ),
            pytest.param(
                lambda: _upload(payload=bytes(23)),
                OptimizerDeviceOperationError,
                "upload payload differs from its exact extent",
                id="upload-short-payload",
            ),
            pytest.param(
                lambda: _upload(purpose="optimizer_state_export"),
                OptimizerDeviceOperationError,
                "upload purpose is outside ARCH-001",
                id="upload-unknown-purpose",
            ),
            pytest.param(
                lambda: MaterializedUniformViewReceipt(_uniform(), _view(), _OWNER, object()),
                TypeError,
                "uniform-view receipts are completed only by an engine adapter",
                id="uniform-receipt-unsealed",
            ),
            pytest.param(
                lambda: DownloadedStateViewReceipt(_download(), bytes(24), object()),
                TypeError,
                "download receipts are completed only by an engine adapter",
                id="download-receipt-unsealed",
            ),
            pytest.param(
                lambda: UploadedStateViewReceipt(_upload(), _view(), _OWNER, object()),
                TypeError,
                "upload receipts are completed only by an engine adapter",
                id="upload-receipt-unsealed",
            ),
            pytest.param(
                lambda: MaterializedUniformViewReceipt._complete(
                    _uniform(), _view(), _OWNER, object()
                ),
                TypeError,
                "uniform-view receipts are completed only by an engine adapter",
                id="uniform-inherited-completion-unsealed",
            ),
            pytest.param(
                lambda: DownloadedStateViewReceipt._complete(_download(), bytes(24), object()),
                TypeError,
                "download receipts are completed only by an engine adapter",
                id="download-inherited-completion-unsealed",
            ),
            pytest.param(
                lambda: UploadedStateViewReceipt._complete(_upload(), _view(), _OWNER, object()),
                TypeError,
                "upload receipts are completed only by an engine adapter",
                id="upload-inherited-completion-unsealed",
            ),
            pytest.param(
                lambda: ExecutedOptimizerResetProgramReceipt._complete(
                    ResetParameterRequest(
                        parameter=_view(),
                        reset_values=_view(),
                        shape=TensorShape((2, 3)),
                        axis=0,
                        fixed_index=0,
                    ),
                    (_view(),),
                    (_OWNER,),
                    object(),
                ),
                TypeError,
                "optimizer reset receipts are completed only by an engine adapter",
                id="reset-inherited-completion-unsealed",
            ),
            pytest.param(
                lambda: ResetParameterRequest(
                    parameter=_view(),
                    reset_values=_view(),
                    shape=TensorShape((2, 3)),
                    axis=cast(Any, 2),
                    fixed_index=0,
                ),
                OptimizerDeviceOperationError,
                "optimizer reset axis must be 0 or 1",
                id="reset-parameter-out-of-range-axis",
            ),
            pytest.param(
                lambda: ResetBinary32MomentsRequest(
                    first_moment=_view(),
                    second_moment=_view(),
                    shape=TensorShape((2, 3)),
                    axis=cast(Any, True),
                    fixed_index=0,
                ),
                OptimizerDeviceOperationError,
                "optimizer reset axis must be 0 or 1",
                id="reset-binary32-bool-axis",
            ),
            pytest.param(
                lambda: ResetBlockwiseQ8MomentsRequest(
                    first_moment_code=_view(),
                    first_moment_scale=_view(),
                    second_moment_code=_view(),
                    second_moment_scale=_view(),
                    shape=TensorShape((2, 3)),
                    scale_shape=TensorShape((1,)),
                    axis=cast(Any, False),
                    fixed_indices=(0,),
                    touched_blocks=(0,),
                ),
                OptimizerDeviceOperationError,
                "optimizer reset axis must be 0 or 1",
                id="reset-q8-bool-axis",
            ),
            pytest.param(
                lambda: _complete_uniform_view(_FORGED, _view(), _OWNER),
                OptimizerDeviceOperationError,
                "completed uniform view has invalid boundary types",
                id="uniform-completion-foreign-request",
            ),
            pytest.param(
                lambda: _complete_download(_FORGED, bytes(24)),
                OptimizerDeviceOperationError,
                "completed download has invalid boundary types",
                id="download-completion-foreign-request",
            ),
            pytest.param(
                lambda: _complete_upload(_FORGED, _view(), _OWNER),
                OptimizerDeviceOperationError,
                "completed upload has invalid boundary types",
                id="upload-completion-foreign-request",
            ),
            pytest.param(
                lambda: _complete_uniform_view(_uniform(), _FORGED, _OWNER),
                OptimizerDeviceOperationError,
                "completed uniform view has invalid boundary types",
                id="uniform-completion-forged-view",
            ),
            pytest.param(
                lambda: _complete_uniform_view(_uniform(), _view(), None),
                OptimizerDeviceOperationError,
                "completed uniform view lacks its lifetime owner",
                id="uniform-completion-without-owner",
            ),
            pytest.param(
                lambda: _complete_download(_download(), cast(Any, bytearray(24))),
                OptimizerDeviceOperationError,
                "completed download has invalid boundary types",
                id="download-completion-bytearray",
            ),
            pytest.param(
                lambda: _complete_download(_download(), bytes(12)),
                OptimizerDeviceOperationError,
                "downloaded payload differs from its exact extent",
                id="download-completion-short",
            ),
            pytest.param(
                lambda: _complete_upload(_upload(), _FORGED, _OWNER),
                OptimizerDeviceOperationError,
                "completed upload has invalid boundary types",
                id="upload-completion-forged-view",
            ),
            pytest.param(
                lambda: _complete_upload(_upload(), _view(), None),
                OptimizerDeviceOperationError,
                "completed upload lacks its lifetime owner",
                id="upload-completion-without-owner",
            ),
        ),
    )
    def should_refuse_a_malformed_request_or_unsealed_receipt(
        self, build: Callable[[], object], error: type[Exception], message: str
    ) -> None:
        # Given: one port value built with one malformed field or outside the adapter seal
        construction = build

        # When: it is constructed
        with pytest.raises(error) as refused:
            construction()

        # Then: the exact rule is refused with its port error type
        assert str(refused.value) == message


class WhenACompletedReceiptIsHeld:
    @pytest.mark.parametrize(
        ("complete", "message"),
        (
            pytest.param(
                lambda: _complete_uniform_view(_uniform(), _view(), _OWNER),
                "'MaterializedUniformViewReceipt' object has no attribute '_retain_completed_view'",
                id="uniform",
            ),
            pytest.param(
                lambda: _complete_upload(_upload(), _view(), _OWNER),
                "'UploadedStateViewReceipt' object has no attribute '_retain_completed_view'",
                id="upload",
            ),
        ),
    )
    def should_refuse_inherited_field_rebinding_and_preserve_sealed_results(
        self,
        complete: Callable[[], MaterializedUniformViewReceipt | UploadedStateViewReceipt],
        message: str,
    ) -> None:
        # Given: a native sealed view receipt with its actual retained result fields.
        receipt = complete()
        retained_view, retained_owner = receipt.tensor_view, receipt._lifetime_owner

        # When: a caller invokes an unexposed mutation method on the sealed receipt.
        with pytest.raises(AttributeError) as caught:
            receipt._retain_completed_view(object(), None)  # type: ignore[union-attr] # negative control: sealed receipts expose no view-rebinding mutation.

        # Then: the operation is absent and no completed field can be rebound through it.
        assert str(caught.value) == message
        assert receipt.tensor_view is retained_view
        assert receipt._lifetime_owner is retained_owner
        assert receipt.completed is True

    @pytest.mark.parametrize(
        ("complete", "message"),
        (
            pytest.param(
                lambda: _complete_uniform_view(_uniform(), _view(), _OWNER),
                "MaterializedUniformViewReceipt is immutable",
                id="uniform",
            ),
            pytest.param(
                lambda: _complete_download(_download(), bytes(24)),
                "DownloadedStateViewReceipt is immutable",
                id="download",
            ),
            pytest.param(
                lambda: _complete_upload(_upload(), _view(), _OWNER),
                "UploadedStateViewReceipt is immutable",
                id="upload",
            ),
        ),
    )
    def should_stay_completed_and_refuse_every_assignment(
        self, complete: Callable[[], Any], message: str
    ) -> None:
        # Given: one receipt sealed by its adapter completion function
        receipt = complete()

        # When: a caller tries to reopen it
        with pytest.raises(AttributeError) as refused:
            receipt._completed = False

        # Then: the assignment is refused and the receipt stays completed
        assert (str(refused.value), receipt.completed) == (message, True)

    def should_expose_exactly_the_completed_request_and_results(self) -> None:
        # Given: one request of each transfer kind and the views the adapter produced
        uniform, download, upload, view = _uniform(), _download(), _upload(), _view()

        # When: each is sealed by its completion function
        receipts = (
            _complete_uniform_view(uniform, view, _OWNER),
            _complete_download(download, bytes(range(24))),
            _complete_upload(upload, view, _OWNER),
        )

        # Then: each receipt exposes its own request identity and results, never a copy
        assert (receipts[0].request, receipts[0].tensor_view) == (uniform, view)
        assert (receipts[1].request, receipts[1].payload) == (download, bytes(range(24)))
        assert (receipts[2].request_identity, receipts[2].tensor_view) == (
            upload.request_identity,
            view,
        )


class WhenASliceResetRequestUsesRowAxis:
    def should_accept_row_axis_for_all_slice_reset_requests(self) -> None:
        # Given: the same rank-two payloads used in the invalid-axis refusal rows with axis=0.
        view = _view()

        # When: constructing all three slice reset request classes with exact integer axis=0.
        parameter = ResetParameterRequest(
            parameter=view,
            reset_values=view,
            shape=TensorShape((2, 3)),
            axis=0,
            fixed_index=0,
        )
        binary32 = ResetBinary32MomentsRequest(
            first_moment=view,
            second_moment=view,
            shape=TensorShape((2, 3)),
            axis=0,
            fixed_index=0,
        )
        q8 = ResetBlockwiseQ8MomentsRequest(
            first_moment_code=view,
            first_moment_scale=view,
            second_moment_code=view,
            second_moment_scale=view,
            shape=TensorShape((2, 3)),
            scale_shape=TensorShape((1,)),
            axis=0,
            fixed_indices=(0,),
            touched_blocks=(0,),
        )

        # Then: all three construct slot-only in written field order with exact row identities.
        assert (
            parameter.program_identity,
            binary32.program_identity,
            q8.program_identity,
        ) == (
            OptimizerResetProgramIdentity.RESET_PARAMETER_ROW,
            OptimizerResetProgramIdentity.RESET_BINARY32_MOMENTS_ROW,
            OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_ROW,
        )
        assert all(not hasattr(req, "__dict__") for req in (parameter, binary32, q8))
        assert tuple(item.name for item in fields(ResetParameterRequest)) == (
            "parameter",
            "reset_values",
            "shape",
            "axis",
            "fixed_index",
        )
