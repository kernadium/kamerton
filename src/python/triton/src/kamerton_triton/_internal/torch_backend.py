# MCORE allows PyTorch only here; owner=Triton
"""Torch storage, allocation, device, and pointer mechanics for the Triton engine."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from kamerton_python_shared.data_type.storage import TensorViewClass

from kamerton_triton._internal.launch_value_sources import LAUNCH_VALUE_SOURCES
from kamerton_triton.data_type.element_data_type import ElementDataType
from kamerton_triton.data_type.layout import (
    MAXIMUM_UNSIGNED_64,
    NormalizedLayoutTransform,
    TensorViewError,
    TensorViewErrorCode,
    _refuse,
    _slowest_to_fastest_axis_order,
)
from kamerton_triton.data_type.tensor_view import (
    StorageIdentity,
    TensorView,
    TensorViewDescriptor,
    _admit_backend_binding,
    _borrow_backend_binding,
)

_TORCH_DATA_TYPES = {
    torch.float32: ElementDataType.FP32,
    torch.float64: ElementDataType.FP64,
    torch.float16: ElementDataType.FP16,
    torch.bfloat16: ElementDataType.BF16,
    torch.uint8: ElementDataType.UINT8,
    torch.int8: ElementDataType.INT8,
    torch.uint32: ElementDataType.UINT32,
    torch.uint64: ElementDataType.UINT64,
}
_TORCH_DTYPES_BY_ELEMENT_DATA_TYPE = {
    element_data_type: torch_dtype for torch_dtype, element_data_type in _TORCH_DATA_TYPES.items()
}
_FP32_PAYLOAD_BYTE_COUNT = 4
_RANK_TWO = 2
_DEVICE_IDENTITY_CACHE: dict[torch.device, dict[str, str]] = {}


def capture_descriptor(
    tensor: object,
    transform: NormalizedLayoutTransform,
) -> TensorViewDescriptor:
    """Capture all nine fields from one exact strided Torch allocation."""

    framework_tensor = _require_framework_tensor(tensor)
    shape_dimensions = tuple(int(dimension) for dimension in framework_tensor.shape)
    strides_elements = tuple(int(stride) for stride in framework_tensor.stride())
    return TensorViewDescriptor(
        rank=framework_tensor.dim(),
        shape_dimensions=shape_dimensions,
        strides_elements=strides_elements,
        storage_offset_elements=int(framework_tensor.storage_offset()),
        storage_extent_elements=_storage_extent_elements(framework_tensor),
        storage_identity=StorageIdentity._capture(framework_tensor.untyped_storage()),
        axis_order=_slowest_to_fastest_axis_order(strides_elements),
        transform=transform,
        element_dtype=_element_dtype(framework_tensor),
    )


def _verify_tensor_matches_descriptor(
    framework_tensor: torch.Tensor,
    descriptor: TensorViewDescriptor,
) -> None:
    if type(descriptor) is not TensorViewDescriptor:
        raise TypeError("descriptor must be an exact TensorViewDescriptor")
    actual_shape = tuple(int(dimension) for dimension in framework_tensor.shape)
    actual_strides = tuple(int(stride) for stride in framework_tensor.stride())
    if descriptor.shape_dimensions != actual_shape or descriptor.rank != framework_tensor.dim():
        _refuse(TensorViewErrorCode.SHAPE_MISMATCH, "descriptor shape differs from tensor")
    if descriptor.strides_elements != actual_strides:
        _refuse(TensorViewErrorCode.STRIDES_MISMATCH, "descriptor strides differ from tensor")
    if descriptor.storage_offset_elements != int(framework_tensor.storage_offset()):
        _refuse(
            TensorViewErrorCode.STORAGE_OFFSET_MISMATCH,
            "descriptor storage offset differs from tensor",
        )
    if descriptor.storage_extent_elements != _storage_extent_elements(framework_tensor):
        _refuse(
            TensorViewErrorCode.STORAGE_EXTENT_MISMATCH,
            "descriptor storage extent differs from the complete allocation",
        )
    if descriptor.storage_identity != StorageIdentity._capture(framework_tensor.untyped_storage()):
        _refuse(
            TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH,
            "descriptor storage identity differs from the live allocation",
        )
    if descriptor.element_dtype is not _element_dtype(framework_tensor):
        _refuse(
            TensorViewErrorCode.ELEMENT_DTYPE_MISMATCH,
            "descriptor element dtype differs from tensor storage",
        )


def authenticate_tensor(
    tensor: object,
    descriptor: TensorViewDescriptor,
) -> TensorView:
    """Authenticate a detached descriptor against one exact live Torch allocation."""

    framework_tensor = _require_framework_tensor(tensor)
    _verify_tensor_matches_descriptor(framework_tensor, descriptor)
    return _admit_backend_binding(framework_tensor, descriptor)


def admit_tensor(
    tensor: object,
    transform: NormalizedLayoutTransform,
) -> TensorView:
    """Capture then authenticate a logical Torch tensor without changing storage."""

    return authenticate_tensor(tensor, capture_descriptor(tensor, transform))


def admit_contiguous_tensor(tensor: object) -> TensorView:
    """Admit a fresh canonical Torch result with identity-transform provenance."""

    framework_tensor = _require_framework_tensor(tensor)
    view = admit_tensor(
        framework_tensor,
        NormalizedLayoutTransform.identity(framework_tensor.dim()),
    )
    if view.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
        _refuse(
            TensorViewErrorCode.STRIDES_MISMATCH,
            "fresh result must be zero-offset canonical row-major storage",
        )
    return view


def transpose_rank_two(view: TensorView) -> TensorView:
    """Borrow one rank-two logical transpose with exact LAYOUT-001 provenance."""

    reauthenticate_view(view)
    tensor = logical_tensor(view)
    if tensor.dim() != _RANK_TWO:
        raise TypeError("rank-two transpose requires an exact rank-two TensorView")
    transposed = tensor.transpose(0, 1)
    source_transform = view.descriptor.transform
    admitted = admit_tensor(
        transposed,
        NormalizedLayoutTransform(
            (
                source_transform.source_axis_for_logical_axis[1],
                source_transform.source_axis_for_logical_axis[0],
            ),
            (
                source_transform.step_elements[1],
                source_transform.step_elements[0],
            ),
        ),
    )
    if admitted.descriptor.storage_identity != view.descriptor.storage_identity:
        _refuse(
            TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH,
            "rank-two transpose must preserve exact storage identity",
        )
    return admitted


def logical_tensor(view: TensorView) -> torch.Tensor:
    """Borrow exactly the admitted logical view, never an allocation-origin handle."""

    return _require_framework_tensor(_borrow_backend_binding(view))


def reauthenticate_view(view: TensorView) -> None:
    """Recheck one borrowed binding before descriptor-derived device addressing."""

    if type(view) is not TensorView:
        raise TypeError("view binding must remain an exact TensorView")
    _verify_tensor_matches_descriptor(logical_tensor(view), view.descriptor)


def mutation_version(view: TensorView) -> int:
    """Return the framework's shared in-place mutation epoch for one borrowed binding."""

    if type(view) is not TensorView:
        raise TypeError("mutation tracking requires an exact TensorView")
    return int(logical_tensor(view)._version)


def iter_tensor_payload_bits(view: TensorView) -> Iterator[int]:
    """Reauthenticate storage, then read exact logical payloads without mutating the view."""

    if type(view) is not TensorView:
        raise TypeError("finite validation requires an exact admitted TensorView")
    tensor = logical_tensor(view)
    descriptor = view.descriptor
    authenticate_tensor(tensor, descriptor)
    return _iter_authenticated_payload_bits(tensor, descriptor)


def _iter_authenticated_payload_bits(
    tensor: torch.Tensor,
    descriptor: TensorViewDescriptor,
) -> Iterator[int]:
    unsigned_dtype = {
        ElementDataType.FP64: torch.uint64,
        ElementDataType.FP32: torch.uint32,
        ElementDataType.FP16: torch.uint16,
        ElementDataType.BF16: torch.uint16,
    }.get(descriptor.element_dtype)
    # Reinterpret, never numerically convert, floating words before the single
    # blocking device-to-host copy. numpy.flat then visits HOST storage in the
    # same logical C order as the former product-of-indices scalar reads, including
    # offsets and noncontiguous/transposed views. Integer storage keeps its signed
    # interpretation, matching the existing port. No autograd operation is requested.
    storage = tensor.detach()
    if unsigned_dtype is not None:
        storage = storage.view(unsigned_dtype)
    host = storage.cpu().numpy()
    for scalar in host.flat:
        yield int(scalar)


def _kernel_storage_tensor(view: TensorView) -> torch.Tensor:
    """Build a transient allocation-origin pointer handle for one kernel launch."""

    tensor = logical_tensor(view)
    extent = view.descriptor.storage_extent_elements
    try:
        storage_tensor = tensor.as_strided((extent,), (1,), 0)
    except RuntimeError as error:
        raise TensorViewError(
            TensorViewErrorCode.UNSUPPORTED_TENSOR_LAYOUT,
            "the framework cannot expose the admitted allocation origin",
        ) from error
    if (
        storage_tensor.storage_offset() != 0
        or storage_tensor.untyped_storage() is not tensor.untyped_storage()
    ):
        _refuse(
            TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH,
            "the allocation-origin kernel handle must retain exact storage identity",
        )
    return storage_tensor


def same_device(left: TensorView, right: TensorView) -> bool:
    """Return whether both bindings inhabit the same exact Torch device."""

    return logical_tensor(left).device == logical_tensor(right).device


def requires_grad(view: TensorView) -> bool:
    """Return the Torch autograd request bit for an admitted logical view."""

    return bool(logical_tensor(view).requires_grad)


def has_executable_gpu_device(view: TensorView) -> bool:
    """Return whether the admitted binding has an executable CUDA/ROCm Torch device."""

    return logical_tensor(view).device.type == "cuda" and torch.cuda.is_available()


def runtime_device_identity(view: TensorView) -> dict[str, str]:
    """runtime_query: the binding device's name, architecture and UUID, and the HIP runtime."""

    device = logical_tensor(view).device
    cached = _DEVICE_IDENTITY_CACHE.get(device)
    if cached is None:
        properties = torch.cuda.get_device_properties(device)
        cached = {
            "architecture": str(properties.gcnArchName),
            "hip_runtime": str(torch.version.hip),
            "name": str(properties.name),
            "uuid": str(properties.uuid),
        }
        _DEVICE_IDENTITY_CACHE[device] = cached
    return dict(cached)


def allocate_like(view: TensorView) -> torch.Tensor:
    """Allocate one fresh canonical tensor on the binding's current device and stream."""

    tensor, shape = logical_tensor(view), view.descriptor.shape_dimensions
    return torch.empty(shape, dtype=tensor.dtype, device=tensor.device, requires_grad=False)


def allocate_tensor(
    reference: TensorView,
    shape_dimensions: tuple[int, ...],
    element_dtype: ElementDataType,
) -> torch.Tensor:
    """Allocate a fresh canonical tensor on the reference device and current stream."""

    if type(shape_dimensions) is not tuple or any(
        type(dimension) is not int or dimension <= 0 for dimension in shape_dimensions
    ):
        raise TypeError("allocation shape must contain positive integer dimensions")
    if type(element_dtype) is not ElementDataType:
        raise TypeError("allocation dtype must be an exact ElementDataType")
    try:
        torch_dtype = _TORCH_DTYPES_BY_ELEMENT_DATA_TYPE[element_dtype]
    except KeyError as error:
        raise ValueError("allocation dtype has no Torch storage binding") from error
    return torch.empty(
        shape_dimensions,
        dtype=torch_dtype,
        device=logical_tensor(reference).device,
        requires_grad=False,
    )


def bind_fp32_payload_bytes(
    reference: TensorView,
    shape_dimensions: tuple[int, ...],
    payload_bytes: bytes,
) -> torch.Tensor:
    """Copy one privately materialized fp32 payload into fresh device storage."""

    if type(reference) is not TensorView:
        raise TypeError("parameter device anchor must be an exact TensorView")
    if type(shape_dimensions) is not tuple or any(
        type(dimension) is not int or dimension <= 0 for dimension in shape_dimensions
    ):
        raise TypeError("parameter shape must contain positive integer dimensions")
    if type(payload_bytes) is not bytes:
        raise TypeError("parameter payload must be exact immutable bytes")
    element_count = 1
    for dimension in shape_dimensions:
        element_count *= dimension
    if len(payload_bytes) != element_count * _FP32_PAYLOAD_BYTE_COUNT:
        raise ValueError("parameter payload extent differs from its shape")
    reauthenticate_view(reference)
    return bind_payload_bytes(reference, shape_dimensions, ElementDataType.FP32, payload_bytes)


def bind_payload_bytes(
    reference: TensorView, shape: tuple[int, ...], element_dtype: ElementDataType, payload: bytes
) -> torch.Tensor:
    """Copy exact authenticated storage bytes into fresh device storage; no value conversion."""

    result = allocate_tensor(reference, shape, element_dtype)
    if type(payload) is not bytes or len(payload) != result.numel() * element_dtype.byte_count:
        raise ValueError("payload byte extent differs from its shape and element dtype")
    host_bytes = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    # A fresh contiguous allocation flattens to a same-storage view, so bytes land in `result`.
    result.reshape(-1).view(torch.uint8).copy_(host_bytes)
    return result


def allocate_control_flag(view: TensorView) -> torch.Tensor:
    """Allocate one fresh int32 launch flag on the binding's current device and stream."""

    device = logical_tensor(view).device
    return torch.empty((), dtype=torch.int32, device=device, requires_grad=False)


def copy_view_into(destination: object, source: TensorView) -> None:
    """Copy one authenticated view into a fresh same-shape tensor on its device and stream."""

    _require_framework_tensor(destination).copy_(logical_tensor(source))


def flat_element_range(tensor: object, start: int, stop: int) -> torch.Tensor:
    """Borrow a same-storage 1-D element range of one fresh contiguous launch tensor."""

    return _require_framework_tensor(tensor).reshape(-1)[start:stop]


def unsigned_storage_view(
    tensor: object,
    element_dtype: ElementDataType,
) -> torch.Tensor:
    """Expose a fresh result's same-storage unsigned bits to project-owned device IR."""

    framework_tensor = _require_framework_tensor(tensor)
    if type(element_dtype) is not ElementDataType:
        raise TypeError("bit-storage dtype must be an exact ElementDataType")
    expected_dtype = _TORCH_DTYPES_BY_ELEMENT_DATA_TYPE.get(element_dtype)
    unsigned_dtype = {
        ElementDataType.FP32: torch.uint32,
        ElementDataType.BF16: torch.uint16,
        ElementDataType.UINT8: torch.uint8,
    }.get(element_dtype)
    if expected_dtype is None or unsigned_dtype is None:
        raise ValueError("bit-storage view supports only fp32, bfloat16, and uint8 destinations")
    if framework_tensor.dtype is not expected_dtype:
        raise ValueError("bit-storage tensor dtype differs from its semantic destination")
    return framework_tensor.view(unsigned_dtype)


def bind_fp32_scalar(view: TensorView, value: float) -> torch.Tensor:
    """Bind one already-validated binary32 scalar on the current device and stream."""

    return _bind_launch_values(logical_tensor(view).device, value, torch.float32)


def bind_fp32_scalars(view: TensorView, values: tuple[float, ...]) -> tuple[torch.Tensor, ...]:
    """Upload validated scalars once and borrow same-storage scalar pointer views."""

    packed = _bind_launch_values(logical_tensor(view).device, values, torch.float32)
    return tuple(packed.select(0, ordinal) for ordinal in range(len(values)))


def bind_index_metadata(view: TensorView, values: tuple[int, ...]) -> torch.Tensor:
    """Bind authenticated layout integers for one project-owned kernel launch."""

    if type(view) is not TensorView:
        raise TypeError("layout metadata requires an exact TensorView")
    if type(values) is not tuple or not values or any(type(value) is not int for value in values):
        raise TypeError("layout metadata must be a nonempty tuple of exact integers")
    return _bind_launch_values(logical_tensor(view).device, values, torch.int64)


def bind_activity_flags(view: TensorView, flags: bytes) -> torch.Tensor:
    """Bind authenticated cohort activity bytes (0 or 1) as the int64 values the kernels read."""

    if type(view) is not TensorView:
        raise TypeError("cohort activity requires an exact TensorView")
    if type(flags) is not bytes or not flags:
        raise TypeError("cohort activity must be nonempty bytes")
    device = logical_tensor(view).device
    values = torch.frombuffer(bytearray(flags), dtype=torch.uint8).to(torch.int64)
    if device.type != "cuda":
        return values.to(device)
    staged = LAUNCH_VALUE_SOURCES.keep(device, values.pin_memory())
    return staged.to(device, non_blocking=True)


def _bind_launch_values(device: torch.device, values: object, dtype: torch.dtype) -> torch.Tensor:
    """Copy launch values to the device in stream order; GPU sources stay owned until it passes."""

    if device.type != "cuda":
        return torch.tensor(values, dtype=dtype, device=device, requires_grad=False)
    staged = LAUNCH_VALUE_SOURCES.keep(device, torch.tensor(values, dtype=dtype, pin_memory=True))
    return staged.to(device, non_blocking=True)


def retain_for_current_stream(view: TensorView) -> None:
    """Keep reused GPU storage alive through its actual device's current stream."""

    reauthenticate_view(view)
    tensor = logical_tensor(view)
    if tensor.device.type == "cuda":
        tensor.record_stream(torch.cuda.current_stream(tensor.device))


def read_control_flag(flag: object) -> int:
    """Read one control flag; the blocking read completes its stream, releasing staged values."""

    tensor = _require_framework_tensor(flag)
    value = int(tensor.item())
    LAUNCH_VALUE_SOURCES.release(tensor.device)
    return value


def synchronize_current_stream(reference: TensorView) -> None:
    """Complete the selected device's current stream before adapter publication."""

    reauthenticate_view(reference)
    tensor = logical_tensor(reference)
    if tensor.device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("device completion requires an executable GPU")
    torch.cuda.synchronize(tensor.device)
    LAUNCH_VALUE_SOURCES.release(tensor.device)


def _require_framework_tensor(value: object) -> torch.Tensor:
    if type(value) is not torch.Tensor:
        raise TypeError("TensorView storage must be an exact torch.Tensor")
    tensor = value
    if tensor.layout is not torch.strided:
        _refuse(
            TensorViewErrorCode.UNSUPPORTED_TENSOR_LAYOUT,
            "only explicit strided tensor storage is admitted",
        )
    if tensor.is_conj() or tensor.is_neg():
        _refuse(
            TensorViewErrorCode.UNSUPPORTED_TENSOR_TRANSFORM,
            "lazy conjugate or negative tensor bits are not LAYOUT-001 transforms",
        )
    return tensor


def _element_dtype(tensor: torch.Tensor) -> ElementDataType:
    try:
        return _TORCH_DATA_TYPES[tensor.dtype]
    except KeyError as error:
        raise TensorViewError(
            TensorViewErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            "torch storage dtype is outside the closed TensorPack v1 set",
        ) from error


def _storage_extent_elements(tensor: torch.Tensor) -> int:
    element_byte_count = tensor.element_size()
    storage_byte_count = tensor.untyped_storage().nbytes()
    if element_byte_count <= 0 or storage_byte_count % element_byte_count != 0:
        _refuse(
            TensorViewErrorCode.STORAGE_EXTENT_OUT_OF_RANGE,
            "allocation byte count must be exactly divisible by the element dtype size",
        )
    extent = storage_byte_count // element_byte_count
    if not 1 <= extent <= MAXIMUM_UNSIGNED_64:
        _refuse(
            TensorViewErrorCode.STORAGE_EXTENT_OUT_OF_RANGE,
            "complete allocation extent must be a positive unsigned-64 element count",
        )
    return extent
