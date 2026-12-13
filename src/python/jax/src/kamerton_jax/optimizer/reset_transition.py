"""Private python_jax parameter, moment, and cohort reset transition."""

from collections.abc import Callable

from kamerton_python_shared.optimizer.reset.custody import (
    ResetReceiptPort,
    ResetRequestBindings,
    ResetTransitionBindings,
    read_descriptor_shape,
    read_receipt_views,
)
from kamerton_python_shared.optimizer.reset.values import reset_tensor_materials

from kamerton_jax.configuration import TensorShape
from kamerton_jax.data_type import ElementDataType, TensorView

from .errors import (
    OptimizerDeviceOperationError,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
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
from .reset_records import (
    AuthenticatedOptimizerReset,
    OptimizerResetDeviceOperations,
    ResetTensorAxis,
)
from .state import (
    _OPTIMIZER_STATE_TYPES,
    BlockwiseQ8MomentState,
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
    ordinals = tuple(
        sorted(
            {materialized.selection.update_cohort_ordinal for materialized in authenticated.slices}
        )
    )
    request = ResetCohortProductsRequest(
        first_beta_product=previous.first_beta_product.tensor_view,
        second_beta_product=previous.second_beta_product.tensor_view,
        shape=previous.first_beta_product.shape,
        cohort_ordinals=ordinals,
    )
    receipt = execute(request)
    return UpdateCohortAgeState(
        state_tensor(previous.first_beta_product, receipt, 0),
        state_tensor(previous.second_beta_product, receipt, 1),
        previous.update_count,
    )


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
    # JAX includes malformed-argument TypeError/ValueError in its reset port failure scope.
    operation_catch=(
        TypeError,
        ValueError,
        AttributeError,
        MemoryError,
        OptimizerDeviceOperationError,
        RuntimeError,
    ),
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
    codebooks: tuple[TensorView, TensorView] | None = None

    def prepare_codebooks() -> None:
        nonlocal codebooks
        if any(
            type(parameter.first_moment) is BlockwiseQ8MomentState for parameter in assembly.states
        ):
            codebooks = (
                assembly.upload(
                    payload=authenticated.signed_codebook.payload,
                    shape=authenticated.signed_codebook.shape,
                    element_dtype=ElementDataType.FP32,
                    role="signed q8 codebook",
                ),
                assembly.upload(
                    payload=authenticated.unsigned_codebook.payload,
                    shape=authenticated.unsigned_codebook.shape,
                    element_dtype=ElementDataType.FP32,
                    role="unsigned q8 codebook",
                ),
            )

    def reset_q8(
        previous: OptimizerParameterMomentState,
        axis: ResetTensorAxis,
        fixed_indices: tuple[int, ...],
    ) -> OptimizerParameterMomentState:
        if codebooks is None:
            raise OptimizerStateError(
                OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH,
                "q8 reset lacks its authenticated device codebooks",
            )
        return reset_q8_moments(
            previous,
            axis=axis,
            fixed_indices=fixed_indices,
            codebooks=codebooks,
            execute=assembly.execute,
        )

    assembly.reset_materials(
        reset_tensor_materials(authenticated.slices),
        upload_dtype=ElementDataType.FP32,
        reset_q8=reset_q8,
        prepare_programs=prepare_codebooks,
    )
    return (
        tuple(assembly.bindings),
        tuple(assembly.states),
        _reset_products(authenticated, assembly.execute, _OPTIMIZER_STATE_TYPES.state_tensor),
    )


__all__ = ["execute_reset_transition"]
