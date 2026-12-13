"""Torch adapter for statically named optimizer-owned Triton programs."""

from typing import Protocol, cast

from kamerton_python_shared.optimizer.program.input_signatures import (
    OptimizerProgramInputReader,
    authenticate_program_input_signature,
    require_optimizer_parameter_extents,
)
from kamerton_python_shared.optimizer.state.registry_capture import (
    GradientBindingReaders,
    GradientSnapshotSource,
    gradient_registry_snapshot_failure,
)

from kamerton_triton.configuration import ParameterShapePlan, TensorShape
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
    TensorViewError,
)
from kamerton_triton.engine import GradientRegistry
from kamerton_triton.engine.parameters.gradient_registry import GradientRegistryAuthenticationError
from kamerton_triton.kernels._launch_support import LaunchableKernel
from kamerton_triton.optimizer.errors import (
    OptimizerDeviceOperationError,
    OptimizerParameterSourceError,
)
from kamerton_triton.optimizer.freeze import require_cohort_activity
from kamerton_triton.optimizer.ports import (
    OptimizerGradientSnapshot,
    OptimizerParameterBinding,
)
from kamerton_triton.optimizer.program_ports import (
    AdamW32ParameterRequest,
    AdvanceCohortProductsRequest,
    ExecutedOptimizerProgramReceipt,
    HybridBlockwiseParameterRequest,
    OptimizerProgramRequest,
    _complete_optimizer_program,
)

from . import torch_backend
from .compile_policy import STRICT_ENABLE_FP_FUSION
from .optimizer_device_adapter import (
    OptimizerCodebookStorage,
    OptimizerCodebookTables,
    authenticate_optimizer_input_views,
    authenticate_optimizer_output_views,
)

_PROGRAM_BLOCK_SIZE = 256  # contract: OPT-STATE-001 q8 block and bounded vector launch width.
_MAXIMUM_SIGNED_32 = (1 << 31) - 1  # Native tl.program_id/arange parameter offsets are int32.


class _OptimizerProgramModule(Protocol):
    _clear_status_kernel: LaunchableKernel
    _advance_cohort_products_kernel: LaunchableKernel
    _update_parameter_kernel: LaunchableKernel
    _decode_blockwise_moments_kernel: LaunchableKernel
    _encode_active_blockwise_moments_kernel: LaunchableKernel


def _load_program_module() -> _OptimizerProgramModule:
    # Static import: ARCH-001 permits this exact adapter-to-optim-program edge only.
    from kamerton_triton.optimizer.device_program import programs

    return cast(_OptimizerProgramModule, programs)


class GradientRegistrySource(
    GradientSnapshotSource[GradientRegistry, ParameterShapePlan, OptimizerGradientSnapshot]
):
    """Adapt the native registry with its own backend validator and refusal boundary."""

    __slots__ = ()
    _plan_type = ParameterShapePlan
    _source_error = OptimizerParameterSourceError
    _snapshot_failure = gradient_registry_snapshot_failure(
        GradientRegistryAuthenticationError, OptimizerParameterSourceError
    )
    _binding_readers = GradientBindingReaders(
        torch_backend.reauthenticate_view,
        OptimizerParameterBinding,
        GradientRegistryAuthenticationError,
    )
    _snapshot_constructor = OptimizerGradientSnapshot


_program_input_reader = OptimizerProgramInputReader[TensorView, TensorShape, ElementDataType](
    (AdvanceCohortProductsRequest, AdamW32ParameterRequest),
    TensorShape,
    (ElementDataType.FP32, ElementDataType.UINT8),
)


def _authenticate_inputs(request: OptimizerProgramRequest) -> TensorView:
    return authenticate_program_input_signature(
        lambda: _program_input_reader.read(request),
        authenticate_optimizer_input_views,
        lambda: require_cohort_activity(
            request.cohort_activity, request.first_beta_product.descriptor.storage_extent_elements
        ),
        lambda: require_optimizer_parameter_extents(
            request,
            (_MAXIMUM_SIGNED_32, _PROGRAM_BLOCK_SIZE),
            OptimizerDeviceOperationError,
        ),
    )


def _allocate_outputs(request: OptimizerProgramRequest, anchor: TensorView) -> tuple[object, ...]:
    return tuple(
        torch_backend.allocate_tensor(anchor, spec.shape.dimensions, spec.element_dtype)
        for spec in request.output_specs
    )


def _scalar_tensors(
    request: AdamW32ParameterRequest | HybridBlockwiseParameterRequest,
) -> tuple[object, ...]:
    scalars = request.scalars
    return torch_backend.bind_fp32_scalars(
        request.parameter,
        (
            scalars.learning_rate,
            scalars.beta_one,
            scalars.beta_two,
            scalars.optimizer_epsilon,
            scalars.weight_decay,
        ),
    )


def _launch_products(
    module: _OptimizerProgramModule,
    request: AdvanceCohortProductsRequest,
    outputs: tuple[object, ...],
    status: object,
) -> None:
    count = request.first_beta_product.descriptor.storage_extent_elements
    beta_one, beta_two = torch_backend.bind_fp32_scalars(
        request.first_beta_product, (request.beta_one, request.beta_two)
    )
    grid = ((count + _PROGRAM_BLOCK_SIZE - 1) // _PROGRAM_BLOCK_SIZE,)
    module._advance_cohort_products_kernel[grid](
        torch_backend._kernel_storage_tensor(request.first_beta_product),
        torch_backend._kernel_storage_tensor(request.second_beta_product),
        *outputs,
        status,
        beta_one,
        beta_two,
        count,
        torch_backend.bind_activity_flags(request.first_beta_product, request.cohort_activity.bits),
        block_size=_PROGRAM_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )


def _update_arguments(
    request: AdamW32ParameterRequest | HybridBlockwiseParameterRequest,
    moments: tuple[object, object],
    outputs: tuple[object, object, object],
    status: object,
) -> tuple[object, ...]:
    scalars = request.scalars
    return (
        torch_backend._kernel_storage_tensor(request.parameter),
        torch_backend._kernel_storage_tensor(request.gradient),
        *moments,
        torch_backend._kernel_storage_tensor(request.first_beta_product),
        torch_backend._kernel_storage_tensor(request.second_beta_product),
        *outputs,
        status,
        *_scalar_tensors(request),
        scalars.element_count,
        scalars.cohort_base,
        scalars.cohort_divisor,
        scalars.cohort_modulus,
    )


def _launch_adamw32(
    module: _OptimizerProgramModule,
    request: AdamW32ParameterRequest,
    outputs: tuple[object, ...],
    status: object,
) -> None:
    grid = ((request.scalars.element_count + _PROGRAM_BLOCK_SIZE - 1) // _PROGRAM_BLOCK_SIZE,)
    module._update_parameter_kernel[grid](
        *_update_arguments(
            request,
            (
                torch_backend._kernel_storage_tensor(request.first_moment),
                torch_backend._kernel_storage_tensor(request.second_moment),
            ),
            cast(tuple[object, object, object], outputs),
            status,
        ),
        torch_backend.bind_activity_flags(request.parameter, request.cohort_activity.bits),
        cohort_by_modulus=request.scalars.cohort_by_modulus,
        apply_weight_decay=request.scalars.apply_weight_decay,
        block_size=_PROGRAM_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )


def _launch_hybrid(
    module: _OptimizerProgramModule,
    request: HybridBlockwiseParameterRequest,
    outputs: tuple[object, ...],
    status: object,
    codebooks: OptimizerCodebookTables,
) -> None:
    anchor = request.parameter
    shape = request.shape.dimensions
    old_first = torch_backend.allocate_tensor(anchor, shape, ElementDataType.FP32)
    old_second = torch_backend.allocate_tensor(anchor, shape, ElementDataType.FP32)
    next_first = torch_backend.allocate_tensor(anchor, shape, ElementDataType.FP32)
    next_second = torch_backend.allocate_tensor(anchor, shape, ElementDataType.FP32)
    scale_count = request.scale_shape.checked_element_count
    module._decode_blockwise_moments_kernel[(scale_count,)](
        torch_backend._kernel_storage_tensor(request.first_moment_code),
        torch_backend._kernel_storage_tensor(request.first_moment_scale),
        torch_backend._kernel_storage_tensor(request.second_moment_code),
        torch_backend._kernel_storage_tensor(request.second_moment_scale),
        old_first,
        old_second,
        status,
        request.scalars.element_count,
        codebooks.signed_tensor,
        codebooks.unsigned_tensor,
        block_size=_PROGRAM_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )
    update_grid = (
        (request.scalars.element_count + _PROGRAM_BLOCK_SIZE - 1) // _PROGRAM_BLOCK_SIZE,
    )
    update_arguments = _update_arguments(
        request,
        (old_first, old_second),
        (outputs[0], next_first, next_second),
        status,
    )
    cohort_activity_tensor = torch_backend.bind_activity_flags(
        request.parameter, request.cohort_activity.bits
    )
    module._update_parameter_kernel[update_grid](
        *update_arguments,
        cohort_activity_tensor,
        cohort_by_modulus=request.scalars.cohort_by_modulus,
        apply_weight_decay=request.scalars.apply_weight_decay,
        block_size=_PROGRAM_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )
    module._encode_active_blockwise_moments_kernel[(scale_count,)](
        next_first,
        next_second,
        torch_backend._kernel_storage_tensor(request.first_moment_code),
        torch_backend._kernel_storage_tensor(request.first_moment_scale),
        torch_backend._kernel_storage_tensor(request.second_moment_code),
        torch_backend._kernel_storage_tensor(request.second_moment_scale),
        outputs[1],
        outputs[2],
        outputs[3],
        outputs[4],
        status,
        request.scalars.element_count,
        cohort_activity_tensor,
        request.scalars.cohort_base,
        request.scalars.cohort_divisor,
        request.scalars.cohort_modulus,
        codebooks.signed_tensor,
        codebooks.unsigned_tensor,
        cohort_by_modulus=request.scalars.cohort_by_modulus,
        block_size=_PROGRAM_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )


class TorchOptimizerStepDeviceOperations:
    """Allocate, invoke, synchronize, and authenticate the closed python_triton program set."""

    def __init__(self) -> None:
        self._codebooks = OptimizerCodebookStorage()

    def execute_optimizer_program(
        self,
        request: OptimizerProgramRequest,
    ) -> ExecutedOptimizerProgramReceipt:
        if type(request) not in (
            AdvanceCohortProductsRequest,
            AdamW32ParameterRequest,
            HybridBlockwiseParameterRequest,
        ):
            raise OptimizerDeviceOperationError("optimizer program request must be exact")
        try:
            codebooks: OptimizerCodebookTables | None = None
            anchor = _authenticate_inputs(request)
            outputs = _allocate_outputs(request, anchor)
            status = torch_backend.allocate_control_flag(anchor)
            module = _load_program_module()
            module._clear_status_kernel[(1,)](status, enable_fp_fusion=STRICT_ENABLE_FP_FUSION)
            if type(request) is AdvanceCohortProductsRequest:
                _launch_products(module, request, outputs, status)
            elif type(request) is AdamW32ParameterRequest:
                _launch_adamw32(module, request, outputs, status)
            else:
                codebooks = self._codebooks.acquire(anchor)
                _launch_hybrid(module, request, outputs, status, codebooks)
            torch_backend.synchronize_current_stream(anchor)
            if torch_backend.read_control_flag(status) != 0:
                raise OptimizerDeviceOperationError(
                    "optimizer device program refused nonfinite or invalid resident state"
                )
            views = authenticate_optimizer_output_views(
                request,
                anchor,
                outputs,
                "optimizer program output differs from its fresh signature",
            )
            receipt = _complete_optimizer_program(request, views, outputs)
            if codebooks is not None:
                self._codebooks.completed(anchor, codebooks)
            return receipt
        except OptimizerDeviceOperationError:
            raise
        except (MemoryError, RuntimeError, TensorViewError, TypeError, ValueError) as error:
            raise OptimizerDeviceOperationError(
                "optimizer device program allocation/launch/completion failed"
            ) from error


__all__ = ["GradientRegistrySource", "TorchOptimizerStepDeviceOperations"]
