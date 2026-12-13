"""Shared admission of the direct FP32 kernel routes; operators keep their own shapes."""

from __future__ import annotations

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import ElementDataType, TensorView, TensorViewClass, TensorViewError

from .errors import KernelError, KernelErrorCode

DIRECT_EXECUTION = "direct_execution"


class DirectExecutionResult:
    """Fieldless direct-route observations shared by the unchanged operator result records."""

    __slots__ = ()

    @property
    def execution_disposition(self) -> str:
        return DIRECT_EXECUTION

    @property
    def materialization_record_count(self) -> int:
        return 0


def reauthenticate_input(view: TensorView, role: str) -> None:
    """Refuse a foreign object or a view whose live allocation left its admitted descriptor."""

    if type(view) is not TensorView:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            f"{role} must be an exact authenticated TensorView",
        )
    try:
        jax_backend.reauthenticate_view(view)
    except TensorViewError as error:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            f"{role} no longer matches its admitted view",
        ) from error


def require_route_device(view: TensorView, route_name: str) -> None:
    """Refuse a view off the selected route's device, naming that device and its stable code."""

    if not jax_backend.is_route_device(view):
        device = jax_backend.selected_execution_device()
        raise KernelError(
            KernelErrorCode(device.required_code),
            f"{route_name} requires an executed {device.storage_name} device",
        )


def require_direct_route(
    views: tuple[TensorView, ...], operation_name: str, operand_noun: str
) -> None:
    """Admit canonical row-major FP32 views on the route's one device, refusing in that order.

    The operation name and operand noun only spell each operator's existing refusal messages.
    """

    if any(
        view.descriptor.element_dtype is not ElementDataType.FP32
        or view.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        for view in views
    ):
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            f"the direct JAX {operation_name} route accepts canonical-row-major fp32 views only",
        )
    first = views[0]
    if any(not jax_backend.same_device(first, view) for view in views[1:]):
        raise KernelError(
            KernelErrorCode.DEVICE_MISMATCH,
            f"{operation_name} {operand_noun} must inhabit the same exact device",
        )
    require_route_device(first, f"the direct JAX {operation_name} route")


def _output_matches_contract(
    output: TensorView,
    expected_shape: tuple[int, ...] | None,
    expected_dtype: ElementDataType | None,
) -> bool:
    descriptor = output.descriptor
    if expected_shape is not None:
        if descriptor.rank != len(expected_shape) or descriptor.shape_dimensions != expected_shape:
            return False
        if expected_shape == () and descriptor.storage_extent_elements != 1:
            return False
    return expected_dtype is None or descriptor.element_dtype is expected_dtype


def require_fresh_kernel_output(
    sources: tuple[TensorView, ...],
    output: TensorView,
    *,
    message: str,
    expected_shape: tuple[int, ...] | None = None,
    expected_dtype: ElementDataType | None = None,
) -> None:
    """Refuse output aliasing with any input or any shape/dtype contract mismatch."""

    output_identity = output.descriptor.storage_identity
    if any(
        source.descriptor.storage_identity == output_identity for source in sources
    ) or not _output_matches_contract(output, expected_shape, expected_dtype):
        raise KernelError(KernelErrorCode.OUTPUT_ALIASING, message)


def require_fresh_kernel_outputs(
    sources: tuple[TensorView, ...],
    outputs: tuple[TensorView, ...],
    *,
    message: str,
    expected_shapes: tuple[tuple[int, ...], ...] | None = None,
    expected_dtype: ElementDataType | None = None,
) -> None:
    """Refuse output-to-input or mutual output aliasing and any shape/dtype mismatch."""

    source_identities = {source.descriptor.storage_identity for source in sources}
    output_identities = {output.descriptor.storage_identity for output in outputs}
    if len(output_identities) != len(outputs) or not source_identities.isdisjoint(
        output_identities
    ):
        raise KernelError(KernelErrorCode.OUTPUT_ALIASING, message)
    shapes: tuple[tuple[int, ...] | None, ...] = (
        (None,) * len(outputs) if expected_shapes is None else expected_shapes
    )
    if any(
        not _output_matches_contract(output, shape, expected_dtype)
        for output, shape in zip(outputs, shapes, strict=True)
    ):
        raise KernelError(KernelErrorCode.OUTPUT_ALIASING, message)
