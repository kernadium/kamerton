"""Private python_triton parameter, moment, and cohort reset transition."""

from collections.abc import Callable

from kamerton_python_shared.optimizer.reset.custody import (
    ResetReceiptPort,
    ResetRequestBindings,
    ResetTransitionBindings,
    read_descriptor_shape,
    read_receipt_views,
)
from kamerton_python_shared.optimizer.reset.values import reset_tensor_materials

from kamerton_triton.configuration import TensorShape
from kamerton_triton.data_type import ElementDataType, TensorView

from .errors import OptimizerDeviceOperationError
from .ports import (
    OptimizerParameterBinding,
    UploadedStateViewReceipt,
    UploadStateViewRequest,
)
from .reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
    ResetBinary32MomentsRequest,
    ResetCohortProductsRequest,
    ResetParameterRequest,
)
from .reset_q8_transition import reset_q8_moments
from .reset_records import AuthenticatedOptimizerReset, OptimizerResetDeviceOperations
from .state import (
    _OPTIMIZER_STATE_TYPES,
    OptimizerParameterMomentState,
    OptimizerStateTensor,
    UpdateCohortAgeState,
)


def _reset_products(
    authenticated: AuthenticatedOptimizerReset,
    execute: Callable[[OptimizerResetProgramRequest], ExecutedOptimizerResetProgramReceipt],
    state_tensor: Callable[
        [OptimizerStateTensor, ExecutedOptimizerResetProgramReceipt, int], OptimizerStateTensor
    ],
) -> UpdateCohortAgeState:
    previous = authenticated.current.optimizer_state.cohort_ages
    first = previous.first_beta_product
    second = previous.second_beta_product
    for materialized in authenticated.slices:
        request = ResetCohortProductsRequest(
            first_beta_product=first.tensor_view,
            second_beta_product=second.tensor_view,
            shape=first.shape,
            cohort_ordinal=materialized.selection.update_cohort_ordinal,
        )
        receipt = execute(request)
        first = state_tensor(first, receipt, 0)
        second = state_tensor(second, receipt, 1)
    return UpdateCohortAgeState(first, second, previous.update_count)


_RESET_BINDINGS = ResetTransitionBindings(
    requests=ResetRequestBindings[TensorView, TensorShape, OptimizerResetProgramRequest](
        parameter=ResetParameterRequest,
        binary32=ResetBinary32MomentsRequest,
    ),
    state_types=_OPTIMIZER_STATE_TYPES,
    binding_port=ResetTransitionBindings.binding_updater(OptimizerParameterBinding),
    receipt_port=ResetReceiptPort(ExecutedOptimizerResetProgramReceipt, read_receipt_views),
    descriptor_shape=read_descriptor_shape,
    replace_binary32_state=_OPTIMIZER_STATE_TYPES.reset_binary32_state(
        OptimizerParameterMomentState
    ),
    # Triton deliberately propagates port TypeError/ValueError; they are not device failures.
    operation_catch=(AttributeError, MemoryError, OptimizerDeviceOperationError, RuntimeError),
)
_RESET_UPLOAD = _RESET_BINDINGS.upload_reader(UploadStateViewRequest, UploadedStateViewReceipt)


def execute_reset_transition(
    authenticated: AuthenticatedOptimizerReset,
    operations: OptimizerResetDeviceOperations,
) -> tuple[
    tuple[OptimizerParameterBinding, ...],
    tuple[OptimizerParameterMomentState, ...],
    UpdateCohortAgeState,
]:
    """Execute all private candidates after complete authority authentication."""

    assembly = _RESET_BINDINGS.open(authenticated, operations, _RESET_UPLOAD)
    assembly.reset_materials(
        reset_tensor_materials(authenticated.slices),
        upload_dtype=ElementDataType.FP32,
        reset_q8=lambda previous, axis, fixed_indices: reset_q8_moments(
            previous,
            axis=axis,
            fixed_indices=fixed_indices,
            execute=assembly.execute,
        ),
    )
    return (
        tuple(assembly.bindings),
        tuple(assembly.states),
        _reset_products(authenticated, assembly.execute, _OPTIMIZER_STATE_TYPES.state_tensor),
    )


__all__ = ["execute_reset_transition"]
