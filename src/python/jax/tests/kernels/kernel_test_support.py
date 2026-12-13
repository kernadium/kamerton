"""Shared helpers of the JAX kernel tests: device views, refusals and output checks.

Each test keeps its own operands and expected values; these helpers only admit views, collect
refusals and compare host copies.
"""

from collections.abc import Callable, Sequence
from functools import partial

import numpy as np

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_jax.kernels import KernelError


def capture_kernel_error(
    action: Callable[[], object], call: str = "the kernel call"
) -> KernelError:
    """Run one kernel call that must refuse, and return its typed refusal."""
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError(f"expected {call} to refuse")


def refusals_with_each_role_replaced(
    kernel: Callable[..., object], operands: Sequence[object], substitutes: Sequence[object]
) -> tuple[KernelError, ...]:
    """Call the kernel once per substitute, with that substitute in place of the operand at the
    same position and every other operand unchanged, and return each call's refusal."""
    return tuple(
        capture_kernel_error(
            partial(kernel, *operands[:role], substitute, *operands[role + 1 :]),
            f"the call with the operand at position {role} replaced",
        )
        for role, substitute in enumerate(substitutes)
    )


def host_view(values: np.ndarray) -> TensorView:
    """Admit host values as a view on the selected JAX backend."""
    return jax_backend.admit_host_array(values)


def rocm_view(values: np.ndarray) -> TensorView:
    """Admit host values on the ROCm device; fail closed when the JAX ROCm backend is absent."""
    view = host_view(values)
    assert jax_backend.is_rocm_device(view), (
        "the focused physical route requires the JAX ROCm PJRT backend"
    )
    return view


def nonidentity_matrix_view(matrix: TensorView) -> TensorView:
    """The same rank-two storage with its axes swapped in the view's transform only: metadata, not
    the exact transpose `jax_backend.transpose_rank_two`. No direct route takes this layout."""
    return jax_backend.admit_array(
        jax_backend.logical_array(matrix),
        NormalizedLayoutTransform((1, 0), (1, 1)),
    )


def nonidentity_vector_view(vector: TensorView) -> TensorView:
    """The same rank-one storage read with a logical step of two in the view's transform only.
    No direct route takes this layout."""
    return jax_backend.admit_array(
        jax_backend.logical_array(vector),
        NormalizedLayoutTransform((0,), (2,)),
    )


def host_bits(view: TensorView) -> np.ndarray:
    """The fp32 bit patterns of the view's values, copied to the host."""
    return np.asarray(jax_backend.copy_to_host(view)).view(np.uint32)


def snapshot_bits(views: Sequence[TensorView]) -> list[np.ndarray]:
    """Independent host copies of each view's fp32 bit patterns."""
    return [host_bits(view).copy() for view in views]


def assert_bits_unchanged(views: Sequence[TensorView], snapshot: Sequence[np.ndarray]) -> None:
    """Each view still holds exactly the bit patterns of its earlier snapshot."""
    for view, before in zip(views, snapshot, strict=True):
        assert host_bits(view).tolist() == before.tolist()


def refusal_keeping_inputs(
    action: Callable[[], object], inputs: Sequence[TensorView]
) -> KernelError:
    """Run one kernel call that must refuse, and check that it left every input unchanged."""
    before = snapshot_bits(inputs)
    error = capture_kernel_error(action)
    assert_bits_unchanged(inputs, before)
    return error


def assert_repeated_exact_outputs(
    first_outputs: Sequence[TensorView],
    second_outputs: Sequence[TensorView],
    expected: Sequence[object],
) -> None:
    """The first run's outputs hold the expected values, and the second run's the same bits."""
    for output, repeated, values in zip(first_outputs, second_outputs, expected, strict=True):
        observed = np.asarray(jax_backend.copy_to_host(output))
        assert observed.tolist() == values
        assert observed.view(np.uint32).tolist() == host_bits(repeated).tolist()


def assert_distinct_buffers(views: Sequence[TensorView]) -> None:
    """Every view owns a device buffer of its own."""
    pointers = {jax_backend.buffer_pointer(view) for view in views}
    assert len(pointers) == len(views)


def assert_canonical_fp32_rocm_output(
    output: TensorView, shape: tuple[int, ...], strides: tuple[int, ...], extent: int
) -> None:
    """The output has this shape, strides and extent, in canonical FP32 storage on ROCm."""
    descriptor = output.descriptor
    assert descriptor.rank == len(shape)
    assert descriptor.shape_dimensions == shape
    assert descriptor.strides_elements == strides
    assert descriptor.storage_extent_elements == extent
    assert_canonical_fp32_rocm_outputs((output,))


def assert_canonical_fp32_rocm_outputs(outputs: Sequence[TensorView]) -> None:
    """Each output is zero-offset, identity-ordered FP32 storage on ROCm device zero."""
    for output in outputs:
        descriptor = output.descriptor
        assert descriptor.storage_offset_elements == 0
        assert descriptor.axis_order == tuple(range(descriptor.rank))
        assert descriptor.transform == NormalizedLayoutTransform.identity(descriptor.rank)
        assert descriptor.element_dtype is ElementDataType.FP32
        assert jax_backend.device_identity(output) == ("kDLROCM", 0)
