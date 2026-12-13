"""Torch runtime adapter for optimizer-owned device-operation ports."""

from dataclasses import dataclass
from threading import Lock
from typing import Protocol

from kamerton_python_shared.data_type.storage import SourceSnapshotFailure
from kamerton_python_shared.optimizer.checkpoint.storage_ports import StateViewDownload
from kamerton_python_shared.optimizer.program.input_signatures import OptimizerInputCustody
from kamerton_python_shared.optimizer.state.registry_capture import (
    ParameterSnapshotReaders,
    ParameterSnapshotSource,
)

from kamerton_triton.configuration import ParameterShapePlan, TensorShape
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
    TensorViewClass,
    TensorViewError,
)
from kamerton_triton.engine import ParameterRegistry
from kamerton_triton.engine.parameters.parameter_registry import (
    ParameterRegistryAuthenticationError,
    reauthenticate_parameter_registry,
)
from kamerton_triton.optimizer.device_program.codebook_data import (
    SIGNED_CODEBOOK_BYTES,
    UNSIGNED_CODEBOOK_BYTES,
)
from kamerton_triton.optimizer.errors import (
    OptimizerDeviceOperationError,
    OptimizerParameterSourceError,
)
from kamerton_triton.optimizer.ports import (
    DownloadedStateViewReceipt,
    DownloadStateViewRequest,
    MaterializedUniformViewReceipt,
    MaterializeUniformViewRequest,
    OptimizerParameterBinding,
    OptimizerParameterSnapshot,
    UploadedStateViewReceipt,
    UploadStateViewRequest,
    _complete_download,
    _complete_uniform_view,
    _complete_upload,
)

from . import torch_backend


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerCodebookTables:
    """Private native owners and authenticated views of the two retained word tables."""

    signed_tensor: object
    unsigned_tensor: object
    signed_view: TensorView
    unsigned_view: TensorView
    signed_version: int
    unsigned_version: int


class OptimizerCodebookStorage:
    """One completed pair per operations instance; pending pairs stay invocation-local."""

    __slots__ = ("_lock", "_ready")

    def __init__(self) -> None:
        self._lock = Lock()
        self._ready: OptimizerCodebookTables | None = None

    def acquire(self, anchor: TensorView) -> OptimizerCodebookTables:
        with self._lock:
            ready = self._ready
        if ready is not None and torch_backend.same_device(anchor, ready.signed_view):
            tables = ready
        else:
            tables = self._bind(anchor)
        self._authenticate(anchor, tables)
        torch_backend.retain_for_current_stream(tables.signed_view)
        torch_backend.retain_for_current_stream(tables.unsigned_view)
        return tables

    def completed(self, anchor: TensorView, tables: OptimizerCodebookTables) -> None:
        """Called only after existing synchronization, admission and receipt construction."""

        self._authenticate(anchor, tables)
        with self._lock:
            self._ready = tables

    @staticmethod
    def _bind(anchor: TensorView) -> OptimizerCodebookTables:
        # Existing byte copies block on first use; no async launch-value staging.
        signed = torch_backend.bind_payload_bytes(
            anchor, (256,), ElementDataType.UINT32, SIGNED_CODEBOOK_BYTES
        )
        unsigned = torch_backend.bind_payload_bytes(
            anchor, (256,), ElementDataType.UINT32, UNSIGNED_CODEBOOK_BYTES
        )
        signed_view = torch_backend.admit_contiguous_tensor(signed)
        unsigned_view = torch_backend.admit_contiguous_tensor(unsigned)
        return OptimizerCodebookTables(
            signed_tensor=signed,
            unsigned_tensor=unsigned,
            signed_view=signed_view,
            unsigned_view=unsigned_view,
            signed_version=torch_backend.mutation_version(signed_view),
            unsigned_version=torch_backend.mutation_version(unsigned_view),
        )

    @staticmethod
    def _authenticate(anchor: TensorView, tables: OptimizerCodebookTables) -> None:
        for view, version in (
            (tables.signed_view, tables.signed_version),
            (tables.unsigned_view, tables.unsigned_version),
        ):
            torch_backend.reauthenticate_view(view)
            if _differs_from_request(view, anchor, TensorShape((256,)), ElementDataType.UINT32) or (
                torch_backend.mutation_version(view) != version
            ):
                raise OptimizerDeviceOperationError(
                    "optimizer codebook storage differs from its retained word binding"
                )


def _reauthenticate_optimizer_view(view: TensorView) -> None:
    """Consult current native custody before device access or receipt publication."""

    torch_backend.reauthenticate_view(view)


def _has_checkpoint_device(view: TensorView) -> bool:
    """Consult the native device predicate at the call boundary."""

    return torch_backend.has_executable_gpu_device(view)


_input_custody = OptimizerInputCustody[TensorView, TensorShape, ElementDataType](
    lambda view: view.descriptor,
    _reauthenticate_optimizer_view,
    lambda anchor, view: (
        not torch_backend.requires_grad(view)
        and torch_backend.has_executable_gpu_device(view)
        and torch_backend.same_device(anchor, view)
    ),
    OptimizerDeviceOperationError,
)


def authenticate_optimizer_input_views(
    expected: tuple[tuple[TensorView, TensorShape, ElementDataType], ...], message: str
) -> TensorView:
    """Authenticate the identical Torch input custody for update and reset program ports."""

    return _input_custody.authenticate(expected, message)


class _ProgramOutputSpec(Protocol):
    @property
    def shape(self) -> TensorShape: ...

    @property
    def element_dtype(self) -> ElementDataType: ...


class _ProgramSignature(Protocol):
    @property
    def input_views(self) -> tuple[TensorView, ...]: ...

    @property
    def output_specs(self) -> tuple[_ProgramOutputSpec, ...]: ...


def authenticate_optimizer_output_views(
    request: _ProgramSignature,
    anchor: TensorView,
    outputs: tuple[object, ...],
    message: str,
) -> tuple[TensorView, ...]:
    """Admit each update or reset program output as its exact fresh, unaliased signature."""

    occupied = {view.descriptor.storage_identity for view in request.input_views}
    views: list[TensorView] = []
    for spec, tensor in zip(request.output_specs, outputs, strict=True):
        view = torch_backend.admit_contiguous_tensor(tensor)
        identity = view.descriptor.storage_identity
        if (
            _differs_from_request(view, anchor, spec.shape, spec.element_dtype)
            or identity in occupied
        ):
            raise OptimizerDeviceOperationError(message)
        occupied.add(identity)
        views.append(view)
    return tuple(views)


def _differs_from_request(
    view: TensorView, anchor: TensorView, shape: TensorShape, element_dtype: ElementDataType
) -> bool:
    """Whether one freshly bound view is not a canonical allocation of the requested shape and
    dtype, free of framework autograd, on the anchor's device."""

    descriptor = view.descriptor
    return (
        descriptor.shape_dimensions != shape.dimensions
        or descriptor.storage_extent_elements != shape.checked_element_count
        or descriptor.element_dtype is not element_dtype
        or descriptor.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        or torch_backend.requires_grad(view)
        or not torch_backend.same_device(anchor, view)
    )


def _aliases_anchor(view: TensorView, anchor: TensorView) -> bool:
    return view.descriptor.storage_identity == anchor.descriptor.storage_identity


def _bind_payload_bytes(request: UploadStateViewRequest) -> object:
    # The request admitted fp32, bf16 or uint8 metadata; bytes are copied without conversion.
    return torch_backend.bind_payload_bytes(
        request.device_anchor,
        request.shape.dimensions,
        request.element_dtype,
        request.payload,
    )


def _payload_bytes(request: DownloadStateViewRequest) -> bytes:
    tensor = torch_backend.logical_tensor(request.tensor_view)
    storage = torch_backend.unsigned_storage_view(tensor, request.element_dtype)
    # Unsigned words serialize to the same native C-order bytes as their uint8 reinterpretation.
    return bytes(storage.cpu().numpy().tobytes(order="C"))


def _download_checkpoint_payload(request: DownloadStateViewRequest) -> bytes:
    """Torch's mutable storage must retain its version across stream completion and readback."""

    view = request.tensor_view
    initial_version = torch_backend.mutation_version(view)
    torch_backend.synchronize_current_stream(view)
    payload = _payload_bytes(request)
    if torch_backend.mutation_version(view) != initial_version:
        raise OptimizerDeviceOperationError(
            "optimizer state changed during explicit checkpoint download"
        )
    return payload


_state_download = StateViewDownload[
    TensorView, TensorShape, ElementDataType, DownloadStateViewRequest, DownloadedStateViewReceipt
](
    request_type=DownloadStateViewRequest,
    reauthenticate=_reauthenticate_optimizer_view,
    executable_device=_has_checkpoint_device,
    transfer=_download_checkpoint_payload,
    complete=_complete_download,
    refusal=OptimizerDeviceOperationError,
    caught_errors=(MemoryError, RuntimeError, TensorViewError, TypeError, ValueError),
    device_message="optimizer state download requires an executable GPU",
)


_parameter_snapshot_readers = ParameterSnapshotReaders(
    reauthenticate_parameter_registry,
    lambda plan: plan,
    OptimizerParameterBinding,
    OptimizerParameterSnapshot,
    OptimizerParameterSourceError,
)


class ParameterRegistrySource(
    ParameterSnapshotSource[ParameterRegistry, ParameterShapePlan, OptimizerParameterSnapshot]
):
    """Bind the exact native plan, registry reader and source refusal."""

    __slots__ = ()
    _plan_type = ParameterShapePlan
    _source_error = OptimizerParameterSourceError
    _snapshot_readers = _parameter_snapshot_readers
    _snapshot_failure = SourceSnapshotFailure(
        (
            AttributeError,
            MemoryError,
            ParameterRegistryAuthenticationError,
            RuntimeError,
            TypeError,
            ValueError,
        ),
        OptimizerParameterSourceError,
        "engine parameter registry authentication failed",
    )


class TorchOptimizerDeviceOperations:
    """Implement allocation/fill/completion without interpreting optimizer policy."""

    def materialize_fresh_uniform_view(
        self,
        request: MaterializeUniformViewRequest,
    ) -> MaterializedUniformViewReceipt:
        """Return one fresh authenticated GPU view after vendor fill completion."""

        if type(request) is not MaterializeUniformViewRequest:
            raise OptimizerDeviceOperationError("uniform-view request must be exact")
        try:
            anchor = request.device_anchor
            torch_backend.reauthenticate_view(anchor)
            if not torch_backend.has_executable_gpu_device(anchor):
                raise OptimizerDeviceOperationError(
                    "optimizer state materialization requires an executable GPU"
                )
            tensor = torch_backend.allocate_tensor(
                anchor,
                request.shape.dimensions,
                request.element_dtype,
            )
            storage = torch_backend.unsigned_storage_view(tensor, request.element_dtype)
            storage.fill_(request.fill_storage_bits)
            torch_backend.synchronize_current_stream(anchor)
            view = torch_backend.admit_contiguous_tensor(tensor)
            if _aliases_anchor(view, anchor) or _differs_from_request(
                view, anchor, request.shape, request.element_dtype
            ):
                raise OptimizerDeviceOperationError(
                    "optimizer device allocation differs from its exact request"
                )
            return _complete_uniform_view(request, view, tensor)
        except OptimizerDeviceOperationError:
            raise
        except (MemoryError, RuntimeError, TensorViewError, TypeError, ValueError) as error:
            raise OptimizerDeviceOperationError(
                "optimizer device allocation/fill/completion failed"
            ) from error

    def download_explicit_state_view(
        self,
        request: DownloadStateViewRequest,
    ) -> DownloadedStateViewReceipt:
        """Return exact immutable host bytes after a checkpoint-only transfer."""

        return _state_download.download(request)

    def upload_authenticated_state_view(
        self,
        request: UploadStateViewRequest,
    ) -> UploadedStateViewReceipt:
        """Return one fresh GPU view after explicit authenticated state admission."""

        if type(request) is not UploadStateViewRequest:
            raise OptimizerDeviceOperationError("upload request must be exact")
        try:
            anchor = request.device_anchor
            torch_backend.reauthenticate_view(anchor)
            if not torch_backend.has_executable_gpu_device(anchor):
                raise OptimizerDeviceOperationError(
                    "optimizer state upload requires an executable GPU"
                )
            tensor = _bind_payload_bytes(request)
            torch_backend.synchronize_current_stream(anchor)
            view = torch_backend.admit_contiguous_tensor(tensor)
            if (
                _aliases_anchor(view, anchor)
                or _differs_from_request(view, anchor, request.shape, request.element_dtype)
                or request.purpose not in ("optimizer_state_checkpoint", "optimizer_reset_material")
            ):
                raise OptimizerDeviceOperationError(
                    "optimizer state upload differs from its exact request"
                )
            return _complete_upload(request, view, tensor)
        except OptimizerDeviceOperationError:
            raise
        except (MemoryError, RuntimeError, TensorViewError, TypeError, ValueError) as error:
            raise OptimizerDeviceOperationError(
                "optimizer state upload/completion failed"
            ) from error


__all__ = ["ParameterRegistrySource", "TorchOptimizerDeviceOperations"]
