"""Torch adapter for statically named optimizer-owned neuron reset programs."""

from typing import Protocol, cast

from kamerton_python_shared.optimizer.program.input_signatures import reset_program_inputs

from kamerton_triton.configuration import TensorShape
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
    TensorViewError,
)
from kamerton_triton.kernels._launch_support import LaunchableKernel
from kamerton_triton.optimizer.errors import OptimizerDeviceOperationError
from kamerton_triton.optimizer.reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
    ResetBinary32MomentsRequest,
    ResetBlockwiseQ8MomentsRequest,
    ResetCohortProductsRequest,
    ResetParameterRequest,
    _complete_optimizer_reset_program,
)

from . import torch_backend
from .compile_policy import STRICT_ENABLE_FP_FUSION
from .optimizer_device_adapter import (
    OptimizerCodebookStorage,
    OptimizerCodebookTables,
    TorchOptimizerDeviceOperations,
    authenticate_optimizer_input_views,
    authenticate_optimizer_output_views,
)

_PROGRAM_BLOCK_SIZE = 256  # contract: OPT-STATE-001 q8 block and launch width.


class _ExistingOptimizerPrograms(Protocol):
    _clear_status_kernel: LaunchableKernel
    _decode_blockwise_moments_kernel: LaunchableKernel
    _encode_blockwise_moments_kernel: LaunchableKernel


class _ResetOptimizerPrograms(Protocol):
    _reset_parameter_slice_kernel: LaunchableKernel
    _reset_binary32_moment_slice_kernel: LaunchableKernel
    _zero_private_moment_slice_kernel: LaunchableKernel
    _reset_cohort_products_kernel: LaunchableKernel


def _load_program_modules() -> tuple[_ExistingOptimizerPrograms, _ResetOptimizerPrograms]:
    # Static imports: ARCH-001 permits these exact adapter-to-optim-program edges only.
    from kamerton_triton.optimizer.device_program import programs, reset_programs

    return cast(_ExistingOptimizerPrograms, programs), cast(_ResetOptimizerPrograms, reset_programs)


def _expected_inputs(
    request: OptimizerResetProgramRequest,
) -> tuple[tuple[TensorView, TensorShape, ElementDataType], ...]:
    return reset_program_inputs(
        request,
        (
            ResetParameterRequest,
            ResetBinary32MomentsRequest,
            ResetBlockwiseQ8MomentsRequest,
        ),
        (TensorShape, ElementDataType.FP32, ElementDataType.UINT8),
        lambda: (),
    )


def _authenticate_inputs(request: OptimizerResetProgramRequest) -> TensorView:
    return authenticate_optimizer_input_views(
        _expected_inputs(request), "optimizer reset input differs from its authenticated signature"
    )


def _allocate_outputs(
    request: OptimizerResetProgramRequest, anchor: TensorView
) -> tuple[object, ...]:
    return tuple(
        torch_backend.allocate_tensor(anchor, spec.shape.dimensions, spec.element_dtype)
        for spec in request.output_specs
    )


def _launch_parameter(
    module: _ResetOptimizerPrograms,
    request: ResetParameterRequest,
    outputs: tuple[object, ...],
    status: object,
) -> None:
    element_count = request.shape.checked_element_count
    grid = ((element_count + _PROGRAM_BLOCK_SIZE - 1) // _PROGRAM_BLOCK_SIZE,)
    module._reset_parameter_slice_kernel[grid](
        torch_backend._kernel_storage_tensor(request.parameter),
        torch_backend._kernel_storage_tensor(request.reset_values),
        outputs[0],
        status,
        element_count,
        request.shape.dimensions[0],
        request.shape.dimensions[1],
        request.fixed_index,
        reset_rows=request.axis == 0,
        block_size=_PROGRAM_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )


def _launch_binary32(
    module: _ResetOptimizerPrograms,
    request: ResetBinary32MomentsRequest,
    outputs: tuple[object, ...],
    status: object,
) -> None:
    element_count = request.shape.checked_element_count
    grid = ((element_count + _PROGRAM_BLOCK_SIZE - 1) // _PROGRAM_BLOCK_SIZE,)
    module._reset_binary32_moment_slice_kernel[grid](
        torch_backend._kernel_storage_tensor(request.first_moment),
        torch_backend._kernel_storage_tensor(request.second_moment),
        outputs[0],
        outputs[1],
        status,
        element_count,
        request.shape.dimensions[0],
        request.shape.dimensions[1],
        request.fixed_index,
        reset_rows=request.axis == 0,
        block_size=_PROGRAM_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )


def _copy_q8_inputs_to_outputs(
    request: ResetBlockwiseQ8MomentsRequest,
    outputs: tuple[object, ...],
) -> None:
    for source, output in zip(request.input_views, outputs, strict=True):
        torch_backend.copy_view_into(output, source)


def _launch_q8(
    modules: tuple[_ExistingOptimizerPrograms, _ResetOptimizerPrograms],
    request: ResetBlockwiseQ8MomentsRequest,
    outputs: tuple[object, ...],
    status: object,
    codebooks: OptimizerCodebookTables,
) -> None:
    anchor = request.first_moment_code
    existing, reset = modules
    element_count = request.shape.checked_element_count
    first = torch_backend.allocate_tensor(anchor, request.shape.dimensions, ElementDataType.FP32)
    second = torch_backend.allocate_tensor(anchor, request.shape.dimensions, ElementDataType.FP32)
    _copy_q8_inputs_to_outputs(request, outputs)
    existing._decode_blockwise_moments_kernel[(request.scale_shape.checked_element_count,)](
        *(torch_backend._kernel_storage_tensor(view) for view in request.input_views),
        first,
        second,
        status,
        element_count,
        codebooks.signed_tensor,
        codebooks.unsigned_tensor,
        block_size=_PROGRAM_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )
    grid = ((element_count + _PROGRAM_BLOCK_SIZE - 1) // _PROGRAM_BLOCK_SIZE,)
    for fixed_index in request.fixed_indices:
        reset._zero_private_moment_slice_kernel[grid](
            first,
            second,
            element_count,
            request.shape.dimensions[1],
            fixed_index,
            reset_rows=request.axis == 0,
            block_size=_PROGRAM_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
    for block_number in request.touched_blocks:
        start = block_number * _PROGRAM_BLOCK_SIZE
        stop = min(start + _PROGRAM_BLOCK_SIZE, element_count)
        scales = (block_number, block_number + 1)
        existing._encode_blockwise_moments_kernel[(1,)](
            torch_backend.flat_element_range(first, start, stop),
            torch_backend.flat_element_range(second, start, stop),
            torch_backend.flat_element_range(outputs[0], start, stop),
            torch_backend.flat_element_range(outputs[1], *scales),
            torch_backend.flat_element_range(outputs[2], start, stop),
            torch_backend.flat_element_range(outputs[3], *scales),
            status,
            stop - start,
            codebooks.signed_tensor,
            codebooks.unsigned_tensor,
            block_size=_PROGRAM_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )


def _launch_products(
    module: _ResetOptimizerPrograms,
    request: ResetCohortProductsRequest,
    outputs: tuple[object, ...],
    status: object,
) -> None:
    element_count = request.shape.checked_element_count
    grid = ((element_count + _PROGRAM_BLOCK_SIZE - 1) // _PROGRAM_BLOCK_SIZE,)
    module._reset_cohort_products_kernel[grid](
        torch_backend._kernel_storage_tensor(request.first_beta_product),
        torch_backend._kernel_storage_tensor(request.second_beta_product),
        outputs[0],
        outputs[1],
        status,
        element_count,
        request.cohort_ordinal,
        block_size=_PROGRAM_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )


class TorchOptimizerResetDeviceOperations(TorchOptimizerDeviceOperations):
    """Admit reset material and execute the closed python_triton neuron reset program set."""

    def __init__(self) -> None:
        self._codebooks = OptimizerCodebookStorage()

    def execute_optimizer_reset_program(
        self,
        request: OptimizerResetProgramRequest,
    ) -> ExecutedOptimizerResetProgramReceipt:
        if type(request) not in ExecutedOptimizerResetProgramReceipt.admitted_request_types:
            raise OptimizerDeviceOperationError("optimizer reset program request must be exact")
        try:
            codebooks: OptimizerCodebookTables | None = None
            anchor = _authenticate_inputs(request)
            outputs = _allocate_outputs(request, anchor)
            status = torch_backend.allocate_control_flag(anchor)
            existing, reset = _load_program_modules()
            existing._clear_status_kernel[(1,)](status, enable_fp_fusion=STRICT_ENABLE_FP_FUSION)
            if isinstance(request, ResetParameterRequest):
                _launch_parameter(reset, request, outputs, status)
            elif isinstance(request, ResetBinary32MomentsRequest):
                _launch_binary32(reset, request, outputs, status)
            elif isinstance(request, ResetBlockwiseQ8MomentsRequest):
                codebooks = self._codebooks.acquire(anchor)
                _launch_q8((existing, reset), request, outputs, status, codebooks)
            else:
                _launch_products(reset, request, outputs, status)
            torch_backend.synchronize_current_stream(anchor)
            if torch_backend.read_control_flag(status) != 0:
                raise OptimizerDeviceOperationError(
                    "optimizer reset refused nonfinite or invalid resident state"
                )
            views = authenticate_optimizer_output_views(
                request, anchor, outputs, "optimizer reset output differs from its fresh signature"
            )
            receipt = _complete_optimizer_reset_program(request, views, outputs)
            if codebooks is not None:
                self._codebooks.completed(anchor, codebooks)
            return receipt
        except OptimizerDeviceOperationError:
            raise
        except (MemoryError, RuntimeError, TensorViewError, TypeError, ValueError) as error:
            raise OptimizerDeviceOperationError(
                "optimizer reset allocation/launch/completion failed"
            ) from error


__all__ = ["TorchOptimizerResetDeviceOperations"]
