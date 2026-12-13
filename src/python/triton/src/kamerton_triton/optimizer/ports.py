"""Backend-free optimizer-owned device-operation ports and receipts."""

from dataclasses import dataclass
from typing import final

from kamerton_python_shared.optimizer.program.custody import (
    ParameterSnapshotPort,
    PersistenceTransferOperations,
    UniformAllocationOperations,
)
from kamerton_python_shared.optimizer.program.metadata import StorageRequestBoundary
from kamerton_python_shared.optimizer.program.receipts import (
    DownloadedPayloadReceipt,
    DownloadViewRequestFields,
    MaterializedViewReceipt,
    OptimizerStateTransferPurpose,
    UniformViewRequestFields,
    UploadedViewReceipt,
    UploadViewRequestFields,
)
from kamerton_python_shared.optimizer.state.registry_capture import (
    GradientSnapshotFields,
    ParameterBindingFields,
    ParameterSnapshotFields,
)

from kamerton_triton.configuration import (
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
)
from kamerton_triton.data_type import ElementDataType, TensorView

from .errors import OptimizerDeviceOperationError, OptimizerParameterSourceError

_RECEIPT_TOKEN = object()
_STORAGE_REQUEST_BOUNDARY = StorageRequestBoundary[TensorView, TensorShape, ElementDataType](
    TensorView,
    TensorShape,
    lambda dtype: dtype in (ElementDataType.FP32, ElementDataType.BF16, ElementDataType.UINT8),
    OptimizerDeviceOperationError,
)


@final
@dataclass(frozen=True, slots=True)
class OptimizerParameterBinding(ParameterBindingFields[ParameterShapeDescriptor, TensorView]):
    """Bind one authenticated graph descriptor to its borrowed device view."""

    _descriptor_type = ParameterShapeDescriptor
    _view_type = TensorView
    _source_error = OptimizerParameterSourceError


@final
@dataclass(frozen=True, slots=True)
class OptimizerParameterSnapshot(ParameterSnapshotFields[OptimizerParameterBinding]):
    """Carry one complete, adapter-authenticated parameter generation."""

    _binding_type = OptimizerParameterBinding
    _source_error = OptimizerParameterSourceError


type OptimizerParameterSource = ParameterSnapshotPort[
    ParameterShapePlan, OptimizerParameterSnapshot
]


@final
@dataclass(frozen=True, slots=True)
class OptimizerGradientSnapshot(GradientSnapshotFields[OptimizerParameterBinding]):
    """Carry complete borrowed gradients bound to their source parameter generation."""

    _binding_type = OptimizerParameterBinding
    _source_error = OptimizerParameterSourceError
    _identity_message = "gradient scope identities must be text"


type OptimizerGradientSource = ParameterSnapshotPort[ParameterShapePlan, OptimizerGradientSnapshot]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class MaterializeUniformViewRequest(
    UniformViewRequestFields[TensorView, TensorShape, ElementDataType]
):
    """Request one fresh device allocation with an exact raw storage pattern."""

    _request_boundary = _STORAGE_REQUEST_BOUNDARY
    _request_error = OptimizerDeviceOperationError


@final
class MaterializedUniformViewReceipt(
    MaterializedViewReceipt[MaterializeUniformViewRequest, TensorView],
    accept_token=lambda token: token is _RECEIPT_TOKEN,
):
    """Retain one completed view and its private adapter lifetime owner."""

    __slots__ = ()


_complete_uniform_view = MaterializedUniformViewReceipt._bind_sealer(_RECEIPT_TOKEN)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class DownloadStateViewRequest(
    DownloadViewRequestFields[
        TensorView, TensorShape, ElementDataType, OptimizerStateTransferPurpose
    ]
):
    """Request one explicit completed device-to-host optimizer-state transfer."""

    _request_boundary = _STORAGE_REQUEST_BOUNDARY
    _request_error = OptimizerDeviceOperationError

    def __post_init__(self) -> None:
        # The original transfer port checks the view before reading other metadata.
        if type(self.tensor_view) is not TensorView:
            raise OptimizerDeviceOperationError("download source must be an exact TensorView")
        DownloadViewRequestFields.__post_init__(self)


@final
class DownloadedStateViewReceipt(
    DownloadedPayloadReceipt[DownloadStateViewRequest],
    accept_token=lambda token: token is _RECEIPT_TOKEN,
):
    """Retain exact immutable host bytes after one explicit completed download."""

    __slots__ = ()


_complete_download = DownloadedStateViewReceipt._bind_sealer(_RECEIPT_TOKEN)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class UploadStateViewRequest(
    UploadViewRequestFields[TensorView, TensorShape, ElementDataType, OptimizerStateTransferPurpose]
):
    """Request one fresh device view from authenticated state-admission bytes."""

    _request_boundary = _STORAGE_REQUEST_BOUNDARY
    _request_error = OptimizerDeviceOperationError

    def __post_init__(self) -> None:
        if type(self.device_anchor) is not TensorView:
            raise OptimizerDeviceOperationError("upload anchor must be an exact TensorView")
        UploadViewRequestFields.__post_init__(self)


@final
class UploadedStateViewReceipt(
    UploadedViewReceipt[UploadStateViewRequest, TensorView],
    accept_token=lambda token: token is _RECEIPT_TOKEN,
):
    """Retain one completed uploaded view and its private adapter lifetime owner."""

    __slots__ = ()


_complete_upload = UploadedStateViewReceipt._bind_sealer(_RECEIPT_TOKEN)

type OptimizerDeviceOperations = UniformAllocationOperations[
    MaterializeUniformViewRequest, MaterializedUniformViewReceipt
]
type OptimizerPersistenceDeviceOperations = PersistenceTransferOperations[
    DownloadStateViewRequest,
    DownloadedStateViewReceipt,
    UploadStateViewRequest,
    UploadedStateViewReceipt,
]


__all__ = [
    "DownloadStateViewRequest",
    "DownloadedStateViewReceipt",
    "MaterializeUniformViewRequest",
    "MaterializedUniformViewReceipt",
    "OptimizerDeviceOperations",
    "OptimizerGradientSnapshot",
    "OptimizerGradientSource",
    "OptimizerParameterBinding",
    "OptimizerParameterSnapshot",
    "OptimizerParameterSource",
    "OptimizerPersistenceDeviceOperations",
    "OptimizerStateTransferPurpose",
    "UploadStateViewRequest",
    "UploadedStateViewReceipt",
]
