"""Storage-only device selection, the engine's Torch device operations, and source binding."""

from collections.abc import Iterator

from kamerton_triton.data_type import ElementDataType, TensorView

from . import capability_runtime, torch_backend


class TorchEngineDeviceOperations:
    """Serve the engine-owned device port from ``torch_backend``, looked up at every call.

    The engine declares the port; this adapter satisfies it structurally and imports nothing from
    the engine. Each operation is the existing backend function, so bits and refusals are unchanged.
    """

    __slots__ = ()

    def reauthenticate_view(self, view: TensorView) -> None:
        torch_backend.reauthenticate_view(view)

    def mutation_version(self, view: TensorView) -> int:
        return torch_backend.mutation_version(view)

    def requires_grad(self, view: TensorView) -> bool:
        return torch_backend.requires_grad(view)

    def same_device(self, left: TensorView, right: TensorView) -> bool:
        return torch_backend.same_device(left, right)

    def has_executable_gpu_device(self, view: TensorView) -> bool:
        return torch_backend.has_executable_gpu_device(view)

    def materialization_device_capacity(self, view: TensorView) -> tuple[int, bool] | None:
        return capability_runtime.materialization_device_capacity(view)

    def iter_tensor_payload_bits(self, view: TensorView) -> Iterator[int]:
        return torch_backend.iter_tensor_payload_bits(view)

    def admit_contiguous_tensor(self, tensor: object) -> TensorView:
        return torch_backend.admit_contiguous_tensor(tensor)

    def transpose_rank_two(self, view: TensorView) -> TensorView:
        return torch_backend.transpose_rank_two(view)

    def bind_fp32_scalar(self, view: TensorView, value: float) -> object:
        return torch_backend.bind_fp32_scalar(view, value)

    def bind_fp32_payload_bytes(
        self, reference: TensorView, shape_dimensions: tuple[int, ...], payload_bytes: bytes
    ) -> object:
        return torch_backend.bind_fp32_payload_bytes(reference, shape_dimensions, payload_bytes)


def create_device_anchor() -> TensorView:
    """Select the existing hip_gpu0 route without a CPU or alternate-provider fallback."""

    return capability_runtime.select_route_device_anchor()


def bind_source_record(
    anchor: TensorView,
    shape: tuple[int, ...],
    dtype: ElementDataType,
    payload: bytes,
) -> TensorView:
    """Copy authenticated source storage bits; no conversion or arithmetic is performed."""

    if dtype not in (ElementDataType.FP32, ElementDataType.UINT32):
        raise ValueError("ordinary source storage must be FP32 or UINT32")
    torch_backend.reauthenticate_view(anchor)
    count = 1
    for dimension in shape:
        if type(dimension) is not int or dimension <= 0:
            raise ValueError("source shape must contain positive integer dimensions")
        count *= dimension
    if type(payload) is not bytes or len(payload) != count * dtype.byte_count:
        raise ValueError("source payload extent differs from its declared shape")
    destination = torch_backend.bind_payload_bytes(anchor, shape, dtype, payload)
    return torch_backend.admit_contiguous_tensor(destination)
