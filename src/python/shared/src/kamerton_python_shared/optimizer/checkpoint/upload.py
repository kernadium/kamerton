"""Checkpoint inventory and receipt readers; native custody bindings retain authority."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal, Protocol, TypedDict, Unpack, cast

from kamerton_python_shared.configuration.metadata import ParameterShape
from kamerton_python_shared.data_type.storage import ParameterStorage, TensorViewClass
from kamerton_python_shared.optimizer.checkpoint.records import (
    PersistedTensorSpec,
    _CheckpointContext,
    _CheckpointPayloadRecord,
    restore_checkpoint_inventory,
)
from kamerton_python_shared.optimizer.checkpoint.storage_ports import (
    StateTransferFailure,
    upload_checkpoint_view,
    uploaded_receipt_fields,
)
from kamerton_python_shared.optimizer.state.custody import StateStorageDescriptor
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode

# Every uploaded checkpoint tensor is a contiguous zero-offset row-major view.
_VIEW_CLASS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR


class _BudgetedPayloadSnapshot[Payloads, Budget](Protocol):
    def __call__(self, value: Payloads, *, resource_budget: Budget | None = None) -> Payloads: ...


@dataclass(frozen=True, slots=True)
class CheckpointInventoryReader[
    Configuration,
    ParameterSource,
    Context,
    Payloads,
    Budget,
    DescriptorIdentity,
    Spec: PersistedTensorSpec,
    Record: _CheckpointPayloadRecord,
    Ledger,
    Identity,
    Tensor,
    Operations,
]:
    """Native snapshot, decode and upload bindings for the shared checkpoint custody order."""

    snapshots: tuple[
        _BudgetedPayloadSnapshot[Payloads, Budget],
        Callable[[DescriptorIdentity], DescriptorIdentity],
        Callable[[Configuration], Budget],
    ]
    read_context: Callable[[Configuration, ParameterSource], Context]
    decode: Callable[
        [Context, Payloads, DescriptorIdentity], tuple[tuple[Record, ...], Ledger, Identity]
    ]
    upload: Callable[[Context, Spec, bytes, Operations, set[object]], Tensor]

    def read(
        self,
        configuration: Configuration,
        parameter_source: ParameterSource,
        payloads: Payloads,
        descriptor_identity: DescriptorIdentity,
        operations: Operations,
    ) -> tuple[Context, dict[str, Tensor], int, Ledger, Identity]:
        """Authenticate every member before native uploads; publication and seals stay native."""

        snapshot_payloads, snapshot_identity, read_budget = self.snapshots
        payloads = snapshot_payloads(payloads, resource_budget=read_budget(configuration))
        descriptor_identity = snapshot_identity(descriptor_identity)
        context = self.read_context(configuration, parameter_source)
        records, ledger, identity = self.decode(context, payloads, descriptor_identity)
        fields = cast(_CheckpointContext[Spec], context)
        tensors, update_count = restore_checkpoint_inventory(
            records,
            fields.parameters,
            fields.inventory,
            lambda spec, payload, occupied: self.upload(
                context, spec, payload, operations, occupied
            ),
        )
        return context, tensors, update_count, ledger, identity


class _ReceiptIdentity(Protocol):
    @property
    def request_identity(self) -> object: ...

    @property
    def completed(self) -> bool: ...


class _CheckpointSpec(Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def shape(self) -> ParameterShape: ...

    @property
    def element_dtype(self) -> object: ...


class _CheckpointRequest(Protocol):
    @property
    def request_identity(self) -> object: ...


def uploaded_metadata[Receipt: _ReceiptIdentity, View, Descriptor](
    receipt: Receipt,
    readers: tuple[Callable[[Receipt], View], Callable[[View], Descriptor]],
) -> tuple[View, Descriptor, object, bool]:
    """Read view, descriptor, identity and completion once in the original order."""

    read_view, read_descriptor = readers
    view = read_view(receipt)
    descriptor = read_descriptor(view)
    identity = receipt.request_identity
    completed = receipt.completed
    return view, descriptor, identity, completed


@dataclass(frozen=True, slots=True)
class CheckpointUploadReader[
    Spec: _CheckpointSpec,
    View,
    Descriptor: ParameterStorage,
    Receipt: _ReceiptIdentity,
    Request: _CheckpointRequest,
    Tensor,
    Code,
]:
    receipt_type: type[Receipt]
    metadata: Callable[[Receipt], tuple[View, Descriptor, object, bool]]
    error: Callable[[Code, str], Exception]
    mismatch_code: Code
    dtype_identity: bool
    same_device: Callable[[View, Request], bool] | None
    storage_identity: Callable[[View, Descriptor], object]
    construct: Callable[[Spec, Receipt], Tensor]

    def require(
        self,
        receipt: Receipt,
        request: Request,
        custody: tuple[Spec, set[object]],
        messages: tuple[str, str, str],
    ) -> Tensor:
        """Keep exact receipt, storage, optional device and occupied-owner checks in order."""

        spec, occupied = custody
        view, descriptor, identity, completed = uploaded_receipt_fields(
            receipt,
            self.receipt_type,
            self.metadata,
            self.error,
            (self.mismatch_code, messages[0], messages[1]),
        )
        if (
            identity is not request.request_identity
            or completed is not True
            or descriptor.shape_dimensions != spec.shape.dimensions
            or descriptor.storage_extent_elements != spec.shape.checked_element_count
            or (
                descriptor.element_dtype is not spec.element_dtype
                if self.dtype_identity
                else descriptor.element_dtype != spec.element_dtype
            )
            or descriptor.view_class is not _VIEW_CLASS
            or (self.same_device is not None and not self.same_device(view, request))
            or self.storage_identity(view, descriptor) in occupied
        ):
            raise self.error(self.mismatch_code, messages[2])
        occupied.add(self.storage_identity(view, descriptor))
        return self.construct(spec, receipt)

    def require_spec(
        self,
        receipt: Receipt,
        request: Request,
        *,
        spec: Spec,
        occupied: set[object],
    ) -> Tensor:
        """Authenticate one checkpoint upload using the standard optimizer upload messages."""

        return self.require(
            receipt,
            request,
            (spec, occupied),
            (
                f"optimizer checkpoint upload returned a foreign receipt for {spec.canonical_name}",
                f"optimizer checkpoint upload receipt is incomplete for {spec.canonical_name}",
                f"optimizer checkpoint upload differs for {spec.canonical_name}",
            ),
        )


class _UploadAnchorBinding[View](Protocol):
    @property
    def tensor_view(self) -> View: ...


class _UploadAnchorParameters[View](Protocol):
    @property
    def bindings(self) -> tuple[_UploadAnchorBinding[View], ...]: ...


class _UploadAnchorContext[View](Protocol):
    @property
    def parameters(self) -> _UploadAnchorParameters[View]: ...


class _CheckpointUploadOperations[Request, Receipt](Protocol):
    def upload_authenticated_state_view(self, request: Request) -> Receipt: ...


class _CheckpointUploadSpec[Shape: ParameterShape, DType](Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def shape(self) -> Shape: ...

    @property
    def byte_extent(self) -> int: ...

    @property
    def element_dtype(self) -> DType: ...


class _CheckpointUploadFields[View, Shape, DType](TypedDict):
    device_anchor: View
    payload: bytes
    purpose: Literal["optimizer_state_checkpoint"]
    shape: Shape
    byte_extent: int
    element_dtype: DType


class _CheckpointUploadRequestFactory[View, Shape, DType, Request](Protocol):
    def __call__(
        self, **fields: Unpack[_CheckpointUploadFields[View, Shape, DType]]
    ) -> Request: ...


class _DirectUploadReceipt(Protocol):
    @property
    def tensor_view(self) -> object: ...

    @property
    def request_identity(self) -> object: ...

    @property
    def completed(self) -> bool: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointTensorUploader[
    View,
    Shape: ParameterShape,
    DType,
    Descriptor: ParameterStorage,
    Request: _CheckpointRequest,
    Receipt: _ReceiptIdentity,
    Tensor,
    Code,
]:
    """Bind native upload construction, receipt authentication and transfer refusal once."""

    construct_request: _CheckpointUploadRequestFactory[View, Shape, DType, Request]
    upload_reader: CheckpointUploadReader[
        _CheckpointUploadSpec[Shape, DType],
        View,
        Descriptor,
        Receipt,
        Request,
        Tensor,
        Code,
    ]
    transfer_failure: StateTransferFailure[Code]

    @staticmethod
    def bind[
        BoundView,
        BoundShape: ParameterShape,
        BoundDType,
        BoundDescriptor: StateStorageDescriptor[object],
        BoundRequest: _CheckpointRequest,
        BoundReceipt: _DirectUploadReceipt,
        BoundTensor,
    ](
        *,
        request_type: _CheckpointUploadRequestFactory[
            BoundView, BoundShape, BoundDType, BoundRequest
        ],
        receipt_type: type[BoundReceipt],
        read_descriptor: Callable[[BoundView], BoundDescriptor],
        tensor_type: Callable[[str, BoundShape, BoundDType, BoundReceipt], BoundTensor],
        transfer_failure: StateTransferFailure[OptimizerStateErrorCode],
    ) -> CheckpointTensorUploader[
        BoundView,
        BoundShape,
        BoundDType,
        BoundDescriptor,
        BoundRequest,
        BoundReceipt,
        BoundTensor,
        OptimizerStateErrorCode,
    ]:
        """Bind native request/receipt/tensor classes to enum-identity checkpoint admission."""

        def read_metadata(
            receipt: BoundReceipt,
        ) -> tuple[BoundView, BoundDescriptor, object, bool]:
            return uploaded_metadata(
                receipt, (lambda exact: cast(BoundView, exact.tensor_view), read_descriptor)
            )

        def construct_tensor(
            spec: _CheckpointUploadSpec[BoundShape, BoundDType], receipt: BoundReceipt
        ) -> BoundTensor:
            return tensor_type(spec.canonical_name, spec.shape, spec.element_dtype, receipt)

        reader = CheckpointUploadReader[
            _CheckpointUploadSpec[BoundShape, BoundDType],
            BoundView,
            BoundDescriptor,
            BoundReceipt,
            BoundRequest,
            BoundTensor,
            OptimizerStateErrorCode,
        ](
            receipt_type,
            read_metadata,
            transfer_failure.error_type,
            OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH,
            True,
            None,
            lambda _view, descriptor: descriptor.storage_identity,
            construct_tensor,
        )
        return CheckpointTensorUploader(
            construct_request=request_type,
            upload_reader=reader,
            transfer_failure=transfer_failure,
        )

    def upload(
        self,
        context: _UploadAnchorContext[View],
        spec: _CheckpointUploadSpec[Shape, DType],
        payload: bytes,
        device_operations: _CheckpointUploadOperations[Request, Receipt],
        occupied: set[object],
    ) -> Tensor:
        """Upload exact checkpoint bytes from the anchored device and admit the receipt."""

        return upload_checkpoint_view(
            spec,
            partial(
                self.construct_request,
                device_anchor=context.parameters.bindings[0].tensor_view,
                payload=payload,
                purpose="optimizer_state_checkpoint",
            ),
            lambda: device_operations.upload_authenticated_state_view,
            lambda receipt, request: self.upload_reader.require_spec(
                receipt, request, spec=spec, occupied=occupied
            ),
            self.transfer_failure,
        )
