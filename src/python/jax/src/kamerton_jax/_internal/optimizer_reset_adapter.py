"""JAX adapter for statically named optimizer-owned neuron reset programs."""

from collections.abc import Callable
from functools import lru_cache
from typing import cast

import jax
from kamerton_python_shared.optimizer.program.input_signatures import reset_program_inputs

from kamerton_jax.configuration import TensorShape
from kamerton_jax.data_type import (
    ElementDataType,
    TensorView,
    TensorViewError,
)
from kamerton_jax.optimizer.errors import OptimizerDeviceOperationError
from kamerton_jax.optimizer.reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramIdentity,
    OptimizerResetProgramRequest,
    ResetBinary32MomentsRequest,
    ResetBlockwiseQ8MomentsRequest,
    ResetParameterRequest,
    _complete_optimizer_reset_program,
)

from . import jax_backend
from .optimizer_device_adapter import (
    JaxOptimizerDeviceOperations,
    _authenticate_program_inputs,
    _authenticate_program_outputs,
    compile_optimizer_program,
)

type _CompiledResetProgram = Callable[..., tuple[jax.Array, ...]]

_CODEBOOK_SHAPE = TensorShape((256,))


@lru_cache(maxsize=1)
def _compiled_programs() -> dict[OptimizerResetProgramIdentity, _CompiledResetProgram]:
    # Static imports: ARCH-001 permits this adapter-to-optim-program edge only.
    from kamerton_jax.optimizer.device_program import reset_programs

    return {
        OptimizerResetProgramIdentity.RESET_PARAMETER_ROW: compile_optimizer_program(
            reset_programs.reset_parameter_row, "fixed_index"
        ),
        OptimizerResetProgramIdentity.RESET_PARAMETER_COLUMN: compile_optimizer_program(
            reset_programs.reset_parameter_column, "fixed_index"
        ),
        OptimizerResetProgramIdentity.RESET_BINARY32_MOMENTS_ROW: compile_optimizer_program(
            reset_programs.reset_binary32_moments_row, "fixed_index"
        ),
        OptimizerResetProgramIdentity.RESET_BINARY32_MOMENTS_COLUMN: compile_optimizer_program(
            reset_programs.reset_binary32_moments_column, "fixed_index"
        ),
        OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_ROW: compile_optimizer_program(
            reset_programs.reset_blockwise_q8_moments_row, "fixed_indices", "touched_blocks"
        ),
        OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_COLUMN: compile_optimizer_program(
            reset_programs.reset_blockwise_q8_moments_column, "fixed_indices", "touched_blocks"
        ),
        OptimizerResetProgramIdentity.RESET_COHORT_PRODUCTS: compile_optimizer_program(
            reset_programs.reset_cohort_products, "cohort_ordinals"
        ),
    }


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
        lambda: _codebook_inputs(request),
    )


def _codebook_inputs(
    request: OptimizerResetProgramRequest,
) -> tuple[tuple[TensorView, TensorShape, ElementDataType], ...]:
    blockwise = cast(ResetBlockwiseQ8MomentsRequest, request)
    return (
        (blockwise.signed_codebook, _CODEBOOK_SHAPE, ElementDataType.FP32),
        (blockwise.unsigned_codebook, _CODEBOOK_SHAPE, ElementDataType.FP32),
    )


def _authenticate_inputs(request: OptimizerResetProgramRequest) -> TensorView:
    return _authenticate_program_inputs(
        _expected_inputs(request),
        "optimizer reset input differs from its authenticated signature",
    )


def _execute_request(request: OptimizerResetProgramRequest) -> tuple[jax.Array, ...]:
    execute = _compiled_programs()[request.program_identity]
    arrays = tuple(jax_backend.logical_array(view) for view in request.input_views)
    if isinstance(request, (ResetParameterRequest, ResetBinary32MomentsRequest)):
        return execute(*arrays, fixed_index=request.fixed_index)
    if isinstance(request, ResetBlockwiseQ8MomentsRequest):
        # Canonical nearest-code distance is binary64. Scope the requirement to this
        # compiler unit rather than changing ambient JAX process configuration.
        with jax.enable_x64():
            return execute(
                arrays,
                fixed_indices=request.fixed_indices,
                touched_blocks=request.touched_blocks,
            )
    return execute(*arrays, cohort_ordinals=request.cohort_ordinals)


def _authenticate_outputs(
    request: OptimizerResetProgramRequest,
    anchor: TensorView,
    arrays: tuple[jax.Array, ...],
) -> tuple[TensorView, ...]:
    return _authenticate_program_outputs(
        request.input_views, request.output_specs, anchor, arrays, "reset"
    )


class JaxOptimizerResetDeviceOperations(JaxOptimizerDeviceOperations):
    """Admit reset material and execute the closed python_jax neuron reset set."""

    def execute_optimizer_reset_program(
        self,
        request: OptimizerResetProgramRequest,
    ) -> ExecutedOptimizerResetProgramReceipt:
        if type(request) not in ExecutedOptimizerResetProgramReceipt.admitted_request_types:
            raise OptimizerDeviceOperationError("optimizer reset program request must be exact")
        try:
            anchor = _authenticate_inputs(request)
            result = _execute_request(request)
            outputs, status = result[:-1], result[-1]
            if bool(jax.device_get(status)):
                raise OptimizerDeviceOperationError(
                    "optimizer reset refused nonfinite or invalid resident state"
                )
            views = _authenticate_outputs(request, anchor, outputs)
            return _complete_optimizer_reset_program(request, views, outputs)
        except OptimizerDeviceOperationError:
            raise
        except (
            KeyError,
            MemoryError,
            RuntimeError,
            TensorViewError,
            TypeError,
            ValueError,
        ) as error:
            raise OptimizerDeviceOperationError(
                "optimizer reset allocation/launch/completion failed"
            ) from error


__all__ = ["JaxOptimizerResetDeviceOperations"]
