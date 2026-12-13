"""JAX runtime adapter for optimizer-owned state-allocation ports."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np
from kamerton_python_shared.data_type.storage import (
    SourceSnapshotFailure,
    parameter_storage_matches,
)
from kamerton_python_shared.optimizer.checkpoint.storage_ports import StateViewDownload
from kamerton_python_shared.optimizer.program.input_signatures import OptimizerInputCustody
from kamerton_python_shared.optimizer.state.registry_capture import (
    ParameterSnapshotReaders,
    ParameterSnapshotSource,
)
from numpy.typing import NDArray

from kamerton_jax._internal.compilation import compile_program
from kamerton_jax.configuration import ParameterShapePlan, TensorShape
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
    TensorViewError,
)
from kamerton_jax.engine import ParameterRegistry
from kamerton_jax.engine.parameters.parameter_registry import (
    ParameterRegistryAuthenticationError,
    reauthenticate_parameter_registry,
)
from kamerton_jax.optimizer.errors import (
    OptimizerDeviceOperationError,
    OptimizerParameterSourceError,
)
from kamerton_jax.optimizer.ports import (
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
from kamerton_jax.optimizer.program_ports import OptimizerProgramOutputSpec

from . import jax_backend

# Fast min/max reductions drop NaN on XLA CPU (verified on JAX 0.12.1); keep it disabled for
# every optimizer program. What refuses a NaN is the programs' pre-encode any(isfinite) status
# over the FP32 values, never a max or min reduction.
NAN_PRESERVING_MIN_MAX = {
    "xla_cpu_enable_fast_min_max": False,
    "xla_gpu_enable_fast_min_max": False,
}


def compile_optimizer_program(
    program: Callable[..., tuple[jax.Array, ...]], *static_argument_names: str
) -> Callable[..., tuple[jax.Array, ...]]:
    """Compile one optimizer device program with the pinned NaN-preserving min/max option."""
    return cast(
        Callable[..., tuple[jax.Array, ...]],
        compile_program(
            program,
            static_argnames=static_argument_names,
            compiler_options=NAN_PRESERVING_MIN_MAX,
        ),
    )


def _admit_fresh_state_array(
    array: jax.Array,
    anchor: TensorView,
    shape: TensorShape,
    element_dtype: ElementDataType,
    refusal_message: str,
) -> TensorView:
    """Authenticate one newly produced native view against its exact allocation request."""
    view = jax_backend.admit_array(array, NormalizedLayoutTransform.identity(array.ndim))
    descriptor = view.descriptor
    if (
        not parameter_storage_matches(
            descriptor, shape, element_dtype, TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        )
        or descriptor.storage_identity == anchor.descriptor.storage_identity
        or not jax_backend.same_device(anchor, view)
        or not jax_backend.is_route_device(view)
    ):
        raise OptimizerDeviceOperationError(refusal_message)
    return view


def _reauthenticate_optimizer_view(view: TensorView) -> None:
    """Consult current native custody before device access or receipt publication."""

    jax_backend.reauthenticate_view(view)


def _has_checkpoint_device(view: TensorView) -> bool:
    """Consult the native device predicate at the call boundary."""

    return jax_backend.is_route_device(view)


_input_custody = OptimizerInputCustody[TensorView, TensorShape, ElementDataType](
    lambda view: view.descriptor,
    _reauthenticate_optimizer_view,
    lambda anchor, view: (
        jax_backend.same_device(anchor, view) and jax_backend.is_route_device(view)
    ),
    OptimizerDeviceOperationError,
)


def _authenticate_program_inputs(
    expected: tuple[tuple[TensorView, TensorShape, ElementDataType], ...],
    refusal_message: str,
) -> TensorView:
    """Retain exact native input signature, device and nonaliasing checks."""
    return _input_custody.authenticate(expected, refusal_message)


def _authenticate_program_outputs(
    input_views: tuple[TensorView, ...],
    output_specs: tuple[OptimizerProgramOutputSpec, ...],
    anchor: TensorView,
    arrays: tuple[jax.Array, ...],
    operation: str,
) -> tuple[TensorView, ...]:
    """Admit native outputs once, rejecting input and earlier-output storage aliases."""
    occupied = {view.descriptor.storage_identity for view in input_views}
    views: list[TensorView] = []
    for spec, array in zip(output_specs, arrays, strict=True):
        view = jax_backend.admit_array(array, NormalizedLayoutTransform.identity(array.ndim))
        descriptor = view.descriptor
        if (
            not parameter_storage_matches(
                descriptor,
                spec.shape,
                spec.element_dtype,
                TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
            )
            or not jax_backend.same_device(anchor, view)
            or not jax_backend.is_route_device(view)
            or descriptor.storage_identity in occupied
        ):
            raise OptimizerDeviceOperationError(
                f"optimizer {operation} output {spec.role} differs from its fresh signature"
            )
        occupied.add(descriptor.storage_identity)
        views.append(view)
    return tuple(views)


def _selected_device(anchor: TensorView) -> jax.Device:
    array = jax_backend.logical_array(anchor)
    devices = array.devices()
    if not array.is_fully_addressable or len(devices) != 1:
        raise OptimizerDeviceOperationError("optimizer anchor must select exactly one device")
    return next(iter(devices))


def _materialize_uniform_array(request: MaterializeUniformViewRequest) -> jax.Array:
    """Copy exact raw fill bits directly onto the selected device without XLA autotune fusions.

    Compiling broadcast fills via XLA JIT forces an autotune-cache lookup on kLoop broadcast
    fusions under KAMERTON_TUNING_PHASE=replay during init; direct device_put preserves raw bits
    (including subnormals and -0.0) on both CPU and ROCm without compiling per-shape kernels.
    """
    device = _selected_device(request.device_anchor)
    dimensions = request.shape.dimensions
    host_values: NDArray[Any]
    if request.element_dtype is ElementDataType.FP32:
        host_values = np.full(dimensions, request.fill_storage_bits, dtype=np.uint32).view(
            np.float32
        )
    elif request.element_dtype is ElementDataType.BF16:
        host_values = np.full(dimensions, request.fill_storage_bits, dtype=np.uint16).view(
            cast(Any, jnp.bfloat16)
        )
    else:
        host_values = np.full(dimensions, request.fill_storage_bits, dtype=np.uint8)
    return cast(jax.Array, jax.device_put(host_values, device=device, may_alias=False))


def _upload_array(request: UploadStateViewRequest) -> jax.Array:
    device = _selected_device(request.device_anchor)
    dimensions = request.shape.dimensions
    host_values: NDArray[Any]
    if request.element_dtype is ElementDataType.FP32:
        host_values = (
            np.frombuffer(bytearray(request.payload), dtype="<u4")
            .astype(np.uint32, copy=False)
            .view(np.float32)
            .reshape(dimensions)
        )
    elif request.element_dtype is ElementDataType.BF16:
        host_values = (
            np.frombuffer(bytearray(request.payload), dtype="<u2")
            .astype(np.uint16, copy=False)
            .view(cast(Any, jnp.bfloat16))
            .reshape(dimensions)
        )
    else:
        host_values = np.frombuffer(bytearray(request.payload), dtype=np.uint8).reshape(dimensions)
    return cast(jax.Array, jax.device_put(host_values, device=device, may_alias=False))


def _download_payload(request: DownloadStateViewRequest) -> bytes:
    values = jax_backend.logical_array(request.tensor_view)
    _await_completion(values)
    host_values = np.ascontiguousarray(jax.device_get(values))
    if request.element_dtype is ElementDataType.UINT8:
        return host_values.astype(np.uint8, copy=False).tobytes(order="C")
    if request.element_dtype is ElementDataType.FP32:
        return host_values.view(np.uint32).astype("<u4", copy=False).tobytes(order="C")
    return host_values.view(np.uint16).astype("<u2", copy=False).tobytes(order="C")


def _await_completion(array: jax.Array) -> None:
    array.block_until_ready()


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


def _state_download() -> StateViewDownload[
    TensorView, TensorShape, ElementDataType, DownloadStateViewRequest, DownloadedStateViewReceipt
]:
    """The checkpoint download admission, refusing in the selected route device's words."""
    device = jax_backend.selected_execution_device()
    return StateViewDownload(
        request_type=DownloadStateViewRequest,
        reauthenticate=_reauthenticate_optimizer_view,
        executable_device=_has_checkpoint_device,
        transfer=_download_payload,
        complete=_complete_download,
        refusal=OptimizerDeviceOperationError,
        caught_errors=(MemoryError, RuntimeError, TensorViewError, TypeError, ValueError),
        device_message=(
            f"optimizer state download requires an executable {device.storage_name} device"
        ),
    )


class _StateTransferRequest(Protocol):
    @property
    def device_anchor(self) -> TensorView: ...

    @property
    def shape(self) -> TensorShape: ...

    @property
    def element_dtype(self) -> ElementDataType: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class _StateTransferOperation[Request: _StateTransferRequest, Receipt]:
    """Named admission, transfer, completion and refusal messages for one fresh state view."""

    request_type: type[Request]
    produce: Callable[[Request], jax.Array]
    complete: Callable[[Request, TensorView, jax.Array], Receipt]
    exact_request_message: str
    device_action: str
    mismatch_message: str
    failure_message: str

    def execute(self, request: Request) -> Receipt:
        if type(request) is not self.request_type:
            raise OptimizerDeviceOperationError(self.exact_request_message)
        try:
            anchor = request.device_anchor
            jax_backend.reauthenticate_view(anchor)
            if not jax_backend.is_route_device(anchor):
                device = jax_backend.selected_execution_device()
                raise OptimizerDeviceOperationError(
                    f"optimizer state {self.device_action} requires an executable "
                    f"{device.storage_name} device"
                )
            array = self.produce(request)
            _await_completion(array)
            view = _admit_fresh_state_array(
                array,
                anchor,
                request.shape,
                request.element_dtype,
                self.mismatch_message,
            )
            return self.complete(request, view, array)
        except OptimizerDeviceOperationError:
            raise
        except (MemoryError, RuntimeError, TensorViewError, TypeError, ValueError) as error:
            raise OptimizerDeviceOperationError(self.failure_message) from error


class JaxOptimizerDeviceOperations:
    """Allocate and raw-fill JAX storage without interpreting optimizer policy."""

    def materialize_fresh_uniform_view(
        self,
        request: MaterializeUniformViewRequest,
    ) -> MaterializedUniformViewReceipt:
        """Return one fresh authenticated view on the route's device after completion."""

        return _StateTransferOperation(
            request_type=MaterializeUniformViewRequest,
            produce=_materialize_uniform_array,
            complete=_complete_uniform_view,
            exact_request_message="uniform-view request must be exact",
            device_action="materialization",
            mismatch_message="optimizer device allocation differs from its exact request",
            failure_message="optimizer device allocation/fill/completion failed",
        ).execute(request)

    def download_explicit_state_view(
        self,
        request: DownloadStateViewRequest,
    ) -> DownloadedStateViewReceipt:
        """Return exact immutable host bytes after a checkpoint-only transfer."""

        return _state_download().download(request)

    def upload_authenticated_state_view(
        self,
        request: UploadStateViewRequest,
    ) -> UploadedStateViewReceipt:
        """Copy authenticated checkpoint/reset bytes to one fresh completed route-device view."""

        return _StateTransferOperation(
            request_type=UploadStateViewRequest,
            produce=_upload_array,
            complete=_complete_upload,
            exact_request_message="upload request must be exact",
            device_action="upload",
            mismatch_message="optimizer state upload differs from its exact request",
            failure_message="optimizer state upload/copy/completion failed",
        ).execute(request)


__all__ = ["JaxOptimizerDeviceOperations", "ParameterRegistrySource"]
