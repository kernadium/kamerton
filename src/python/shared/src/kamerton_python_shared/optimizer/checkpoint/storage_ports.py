"""Native storage-port orchestration with exact caller-owned receipt and refusal bindings."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal, Protocol, cast

from kamerton_python_shared.configuration.metadata import ParameterShape
from kamerton_python_shared.data_type.storage import ParameterStorage as _ParameterStorage
from kamerton_python_shared.data_type.storage import (
    TensorViewClass,
    parameter_storage_matches,
)
from kamerton_python_shared.optimizer.checkpoint.records import (
    _TensorInventory,
    materialize_inventory_tensors,
)
from kamerton_python_shared.optimizer.state.custody import (
    StateStorageDescriptor,
    require_fresh_allocation_metadata,
)
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode

# Every downloaded or allocated state tensor is a contiguous zero-offset row-major view.
_VIEW_CLASS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR


class _ReceiptView(Protocol):
    @property
    def descriptor(self) -> _ParameterStorage: ...


class _DownloadRequest[View, Shape: ParameterShape, DType](Protocol):
    @property
    def tensor_view(self) -> View: ...

    @property
    def shape(self) -> Shape: ...

    @property
    def element_dtype(self) -> DType: ...

    @property
    def purpose(self) -> str: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class StateViewDownload[
    View: _ReceiptView,
    Shape: ParameterShape,
    DType,
    Request,
    Receipt,
]:
    """Mandatory custody/admission for checkpoint downloads; only transfer stays native."""

    request_type: type[Request]
    reauthenticate: Callable[[View], None]
    executable_device: Callable[[View], bool]
    transfer: Callable[[Request], bytes]
    complete: Callable[[Request, bytes], Receipt]
    refusal: type[Exception]
    caught_errors: tuple[type[Exception], ...]
    device_message: str

    def download(self, request: Request) -> Receipt:
        if type(request) is not self.request_type:
            raise self.refusal("download request must be exact")
        try:
            fields = cast(_DownloadRequest[View, Shape, DType], request)
            view = fields.tensor_view
            self.reauthenticate(view)
            if not self.executable_device(view):
                raise self.refusal(self.device_message)
            if (
                not parameter_storage_matches(
                    view.descriptor, fields.shape, fields.element_dtype, _VIEW_CLASS
                )
                or fields.purpose != "optimizer_state_checkpoint"
            ):
                raise self.refusal("optimizer state download differs from its exact request")
            payload = self.transfer(request)
            self.reauthenticate(view)
            return self.complete(request, payload)
        except self.refusal:
            raise
        except self.caught_errors as error:
            raise self.refusal("optimizer state download/completion failed") from error


class _AllocationReceipt[View: _ReceiptView](Protocol):
    @property
    def tensor_view(self) -> View: ...

    @property
    def completed(self) -> bool: ...

    @property
    def request(self) -> object: ...


def allocation_receipt_fields[View: _ReceiptView, Descriptor, Code](
    receipt: _AllocationReceipt[View],
    receipt_type: type[_AllocationReceipt[View]],
    error_type: Callable[[Code, str], Exception],
    receipt_mismatch: Code,
    read_descriptor: Callable[[View], Descriptor],
) -> tuple[View, Descriptor, bool, object]:
    """Snapshot exact receipt metadata; native binding and dtype policy remain engine-owned."""

    if type(receipt) is not receipt_type:
        raise error_type(receipt_mismatch, "optimizer device adapter returned a foreign receipt")
    try:
        view = receipt.tensor_view
        descriptor = read_descriptor(view)
        completed = receipt.completed
        echoed_request = receipt.request
    except (AttributeError, TypeError, ValueError) as error:
        raise error_type(receipt_mismatch, "optimizer device receipt is incomplete") from error
    return view, descriptor, completed, echoed_request


@dataclass(frozen=True, slots=True)
class AllocationReceiptReader[
    View: _ReceiptView,
    Shape: ParameterShape,
    DType,
    Receipt,
    Descriptor: _ParameterStorage,
    Tensor,
]:
    """One allocation-custody operation with exact native receipt, storage and result bindings."""

    receipt_type: type[_AllocationReceipt[View]]
    read_descriptor: Callable[[View], Descriptor]
    error_type: Callable[[OptimizerStateErrorCode, str], Exception]
    construct_tensor: Callable[[str, Shape, DType, Receipt], Tensor]

    def authenticate(
        self,
        receipt: Receipt,
        request: _AllocationRequestMetadata[Shape, DType],
        canonical_name: str,
        storage_identities: set[object],
    ) -> Tensor:
        """Retain foreign/incomplete/mismatch/alias checks in their original short-circuit order."""

        mismatch = OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH
        aliasing = OptimizerStateErrorCode.OUTPUT_ALIASING
        _, descriptor, completed, echoed_request = allocation_receipt_fields(
            cast(_AllocationReceipt[View], receipt),
            self.receipt_type,
            self.error_type,
            mismatch,
            self.read_descriptor,
        )
        require_fresh_allocation_metadata(
            cast(StateStorageDescriptor[object], descriptor),
            (completed, echoed_request, request),
            lambda: (
                not parameter_storage_matches(
                    descriptor,
                    request.shape,
                    request.element_dtype,
                    _VIEW_CLASS,
                )
            ),
            storage_identities,
            (partial(self.error_type, mismatch), partial(self.error_type, aliasing)),
        )
        return self.construct_tensor(canonical_name, request.shape, request.element_dtype, receipt)


class _AllocationRequestMetadata[Shape, DType](Protocol):
    @property
    def shape(self) -> Shape: ...

    @property
    def element_dtype(self) -> DType: ...


class _StateViewMetadata[Shape, DType](Protocol):
    @property
    def shape(self) -> Shape: ...

    @property
    def byte_extent(self) -> int: ...

    @property
    def element_dtype(self) -> DType: ...

    @property
    def canonical_name(self) -> str: ...


class _StateViewRequestFactory[Shape, DType, Request](Protocol):
    def __call__(self, *, shape: Shape, byte_extent: int, element_dtype: DType) -> Request: ...


@dataclass(frozen=True, slots=True)
class StateTransferFailure[Code]:
    """One native typed error binding and the existing operation-specific catch set."""

    error_type: Callable[[Code, str], Exception]
    operation_failed: Code
    caught_errors: tuple[type[Exception], ...]


def transfer_state_view[Shape, DType, Request, Receipt, Code](
    spec: _StateViewMetadata[Shape, DType],
    construct_request: _StateViewRequestFactory[Shape, DType, Request],
    operation_lookup: Callable[[], Callable[[Request], Receipt]],
    failure_role: str,
    failure: StateTransferFailure[Code],
) -> tuple[Request, Receipt]:
    """Copy common metadata through an engine-owned constructor and its actual transfer port.

    Anchor, payload/fill and purpose remain bound by the engine. Construction stays
    outside the original transfer exception boundary; native receipt admission follows.
    """

    request = construct_request(
        shape=spec.shape, byte_extent=spec.byte_extent, element_dtype=spec.element_dtype
    )
    try:
        receipt = operation_lookup()(request)
    except failure.caught_errors as error:
        raise failure.error_type(
            failure.operation_failed, f"{failure_role} for {spec.canonical_name}"
        ) from error
    return request, receipt


class _UniformStateSpec[Shape: ParameterShape, DType](_StateViewMetadata[Shape, DType], Protocol):
    @property
    def fill_storage_bits(self) -> int: ...


class _UniformRequestFactory[View, Shape, DType, Request](Protocol):
    def __call__(
        self,
        *,
        device_anchor: View,
        fill_storage_bits: int,
        shape: Shape,
        byte_extent: int,
        element_dtype: DType,
    ) -> Request: ...


class _UniformBinding[View](Protocol):
    @property
    def tensor_view(self) -> View: ...


class _UniformStorage(_ParameterStorage, Protocol):
    @property
    def storage_identity(self) -> object: ...


class _UniformView(Protocol):
    @property
    def descriptor(self) -> _UniformStorage: ...


class _UniformParameters[View](Protocol):
    @property
    def bindings(self) -> tuple[_UniformBinding[View], ...]: ...


def materialize_initial_tensors[
    View: _UniformView,
    Shape: ParameterShape,
    DType,
    Request,
    Receipt,
    Code,
    Tensor,
](
    inventory: _TensorInventory[_UniformStateSpec[Shape, DType]],
    parameters: _UniformParameters[View],
    construction_and_admission: tuple[
        _UniformRequestFactory[View, Shape, DType, Request],
        Callable[[Receipt, Request, str, set[object]], Tensor],
    ],
    operation_lookup: Callable[[], Callable[[Request], Receipt]],
    failure: StateTransferFailure[Code],
) -> dict[str, Tensor]:
    """Allocate retained raw fills through native ports, authenticating before publication."""

    anchor = parameters.bindings[0].tensor_view
    constructor, authenticate = construction_and_admission
    return materialize_inventory_tensors(
        inventory,
        (binding.tensor_view.descriptor.storage_identity for binding in parameters.bindings),
        lambda spec: transfer_state_view(
            spec,
            partial(constructor, device_anchor=anchor, fill_storage_bits=spec.fill_storage_bits),
            operation_lookup,
            "optimizer state allocation failed",
            failure,
        ),
        lambda receipt, request, spec, identities: authenticate(
            receipt, request, spec.canonical_name, identities
        ),
    )


def materialize_and_publish_state[
    View: _UniformView,
    Shape: ParameterShape,
    DType,
    Request,
    Receipt,
    Tensor,
    State,
](
    inventory: _TensorInventory[_UniformStateSpec[Shape, DType]],
    parameters: _UniformParameters[View],
    allocation: tuple[
        _UniformRequestFactory[View, Shape, DType, Request],
        Callable[[Receipt, Request, str, set[object]], Tensor],
        Callable[[], Callable[[Request], Receipt]],
        StateTransferFailure[OptimizerStateErrorCode],
    ],
    publish: Callable[[dict[str, Tensor]], State],
    build_error: Callable[[OptimizerStateErrorCode, str], Exception],
) -> State:
    """Materialize every initial state tensor with MemoryError refusal, then publish."""

    constructor, authenticate, operation_lookup, failure = allocation
    try:
        tensors = materialize_initial_tensors(
            inventory, parameters, (constructor, authenticate), operation_lookup, failure
        )
    except MemoryError as error:
        raise build_error(
            OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
            "complete optimizer-state candidate allocation failed",
        ) from error
    return publish(tensors)


class _DownloadedStateReceipt(Protocol):
    @property
    def request(self) -> object: ...

    @property
    def completed(self) -> bool: ...

    @property
    def payload(self) -> bytes: ...


class _CheckpointDownloadRequest[View, Shape, DType, Request](Protocol):
    def __call__(
        self,
        *,
        tensor_view: View,
        purpose: Literal["optimizer_state_checkpoint"],
        shape: Shape,
        byte_extent: int,
        element_dtype: DType,
    ) -> Request: ...


@dataclass(frozen=True, slots=True)
class CheckpointDownloader[View, Shape, DType, Request, Receipt: _DownloadedStateReceipt, Code]:
    """Bind native download construction/refusals once; each port lookup remains lazy."""

    construct_request: _CheckpointDownloadRequest[View, Shape, DType, Request]
    receipt_type: type[Receipt]
    failures: tuple[StateTransferFailure[Code], Callable[[str], Exception]]

    def download(
        self,
        view: View,
        spec: _StateViewMetadata[Shape, DType],
        operation_lookup: Callable[[], Callable[[Request], Receipt]],
    ) -> bytes:
        return download_checkpoint_view(
            spec,
            partial(
                self.construct_request,
                tensor_view=view,
                purpose="optimizer_state_checkpoint",
            ),
            operation_lookup,
            self.receipt_type,
            self.failures,
        )


def download_checkpoint_view[Shape, DType, Request, Receipt: _DownloadedStateReceipt, Code](
    spec: _StateViewMetadata[Shape, DType],
    construct_request: _StateViewRequestFactory[Shape, DType, Request],
    operation_lookup: Callable[[], Callable[[Request], Receipt]],
    receipt_type: type[Receipt],
    failures: tuple[StateTransferFailure[Code], Callable[[str], Exception]],
) -> bytes:
    """Read exact completed bytes; native callers supply receipt owner and original catch set."""

    transfer_failure, mismatch = failures
    request, receipt = transfer_state_view(
        spec,
        construct_request,
        operation_lookup,
        "optimizer checkpoint download failed",
        transfer_failure,
    )
    if type(receipt) is not receipt_type:
        raise mismatch(f"optimizer checkpoint returned a foreign receipt for {spec.canonical_name}")
    try:
        echoed_request = receipt.request
        completed = receipt.completed
        payload = receipt.payload
    except (AttributeError, TypeError, ValueError) as error:
        raise mismatch(
            f"optimizer checkpoint receipt is incomplete for {spec.canonical_name}"
        ) from error
    if (
        echoed_request is not request
        or completed is not True
        or type(payload) is not bytes
        or len(payload) != spec.byte_extent
    ):
        raise mismatch(f"optimizer checkpoint receipt differs for {spec.canonical_name}")
    return payload


def upload_checkpoint_view[Shape, DType, Request, Receipt, Code, Tensor](
    spec: _StateViewMetadata[Shape, DType],
    construct_request: _StateViewRequestFactory[Shape, DType, Request],
    operation_lookup: Callable[[], Callable[[Request], Receipt]],
    authenticate: Callable[[Receipt, Request], Tensor],
    failure: StateTransferFailure[Code],
) -> Tensor:
    """Transfer a checkpoint through the native constructor/port, then its owned admission."""

    request, receipt = transfer_state_view(
        spec, construct_request, operation_lookup, "optimizer checkpoint upload failed", failure
    )
    return authenticate(receipt, request)


def uploaded_receipt_fields[Receipt, Fields, Code](
    receipt: Receipt,
    receipt_type: type[Receipt],
    read_fields: Callable[[Receipt], Fields],
    error_type: Callable[[Code, str], Exception],
    failures: tuple[Code, str, str],
) -> Fields:
    """Snapshot upload metadata in the saved boundary using an explicitly native field reader."""

    mismatch, foreign, incomplete = failures
    if type(receipt) is not receipt_type:
        raise error_type(mismatch, foreign)
    try:
        return read_fields(receipt)
    except (AttributeError, TypeError, ValueError) as error:
        raise error_type(mismatch, incomplete) from error
