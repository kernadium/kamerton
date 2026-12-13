"""Failure-atomic device-resident python_triton AdamW apply composition."""

from dataclasses import dataclass
from functools import partial
from typing import Never, final

from kamerton_python_shared.optimizer.program.custody import (
    ProgramReceiptReader,
    ProgramReceiptRefusals,
)
from kamerton_python_shared.optimizer.program.metadata import descriptor_update_scalars
from kamerton_python_shared.optimizer.program.projection import (
    ApplyGenerationOrder,
    StepProgramSpec,
    StepResultPublisher,
    StepScalarTiming,
)
from kamerton_python_shared.optimizer.state.values import (
    StepRequestFields,
    StepResultFields,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapeDescriptor,
    TensorShape,
)
from kamerton_triton.data_type import TensorView

from .errors import (
    OptimizerDeviceOperationError,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from .freeze import FreezeSelection
from .ports import (
    OptimizerGradientSource,
    OptimizerParameterBinding,
    OptimizerParameterSnapshot,
    OptimizerParameterSource,
)
from .program_ports import (
    AdamW32ParameterRequest,
    AdvanceCohortProductsRequest,
    ExecutedOptimizerProgramReceipt,
    HybridBlockwiseParameterRequest,
    OptimizerProgramRequest,
    OptimizerStepDeviceOperations,
    ParameterUpdateScalars,
)
from .state import (
    _OPTIMIZER_STATE_TYPES,
    OptimizerParameterMomentState,
    OptimizerState,
    UpdateCohortAgeState,
)
from .state_identity import state_identity
from .step_validation import AuthenticatedOptimizerStep, authenticate_step

# Freeze authority is part of the consumed transaction, independently of numerical byte equality.
# Previously persisted generation IDs remain opaque saved authority and are adopted unchanged.
_POST_APPLY_GENERATION_DOMAIN = b"kamerton:python_triton:optimizer-apply-generation:v1\x00"


_program_receipt_reader = ProgramReceiptReader[TensorView, object](
    TensorView,
    lambda view: view.descriptor,
    ProgramReceiptRefusals(
        OptimizerStateError,
        partial(OptimizerStateError, OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH),
        partial(OptimizerStateError, OptimizerStateErrorCode.OUTPUT_ALIASING),
    ),
)


def _refuse(code: OptimizerStateErrorCode, message: str) -> Never:
    raise OptimizerStateError(code, message)


@final
@dataclass(frozen=True, slots=True)
class OptimizerStepRequest(
    StepRequestFields[OptimizerParameterSource, OptimizerGradientSource, OptimizerState]
):
    """Bind one native transaction's consumed authorities, without defining wire fields."""

    freeze_selection: FreezeSelection


@final
@dataclass(frozen=True, slots=True)
class OptimizerStepResult(StepResultFields[OptimizerParameterSnapshot, OptimizerState]):
    """Publish a complete fresh parameter snapshot and its matching optimizer state."""


def _update_scalars(
    model: ModelConfiguration,
    descriptor: ParameterShapeDescriptor,
    optimizer: OptimizerConfiguration,
) -> ParameterUpdateScalars:
    return descriptor_update_scalars(
        model,
        descriptor,
        optimizer,
        ParameterUpdateScalars,
        partial(OptimizerStateError, OptimizerStateErrorCode.PARAMETER_PLAN_MISMATCH),
    )


def _execute(
    operations: OptimizerStepDeviceOperations,
    request: OptimizerProgramRequest,
) -> ExecutedOptimizerProgramReceipt:
    try:
        receipt = operations.execute_optimizer_program(request)
    except (AttributeError, MemoryError, OptimizerDeviceOperationError, RuntimeError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
            f"optimizer device program {request.program_identity.value} failed",
        ) from error
    if type(receipt) is not ExecutedOptimizerProgramReceipt:
        _refuse(
            OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH,
            "optimizer device adapter returned a foreign program receipt",
        )
    return receipt


def _authenticate_receipt(
    receipt: ExecutedOptimizerProgramReceipt,
    request: OptimizerProgramRequest,
    occupied: set[object],
) -> tuple[TensorView, ...]:
    return _program_receipt_reader.authenticate(receipt, request, occupied)


_step_programs: StepProgramSpec[
    TensorView,
    TensorShape,
    ParameterUpdateScalars,
    AdvanceCohortProductsRequest,
    AdamW32ParameterRequest | HybridBlockwiseParameterRequest,
] = StepProgramSpec(
    state_types=_OPTIMIZER_STATE_TYPES,
    step_request_type=OptimizerStepRequest,
    advance_cohort_request_type=AdvanceCohortProductsRequest,
    binary32_request_type=AdamW32ParameterRequest,
    hybrid_request_type=HybridBlockwiseParameterRequest,
    binary32_mismatch_message="binary32 program requires two binary32 moment states",
    hybrid_mismatch_message="hybrid program requires two blockwise q8 moment states",
    activity_first=True,
    scalar_timing=StepScalarTiming.AFTER_MOMENT_DISPATCH,
)
_step_publisher = StepResultPublisher(
    state_types=_OPTIMIZER_STATE_TYPES,
    binding_type=OptimizerParameterBinding,
    parameter_state_type=OptimizerParameterMomentState,
    age_type=UpdateCohortAgeState,
    snapshot_type=OptimizerParameterSnapshot,
    state_type=OptimizerState,
    result_type=OptimizerStepResult,
    state_identity=state_identity,
    generation_domain=_POST_APPLY_GENERATION_DOMAIN,
    generation_order=ApplyGenerationOrder.FREEZE_FIRST,
)


def _parameter_request(
    authenticated: AuthenticatedOptimizerStep,
    parameter_number: int,
    products: tuple[TensorView, TensorView],
) -> AdamW32ParameterRequest | HybridBlockwiseParameterRequest:
    return _step_programs.build_parameter_request(
        authenticated, parameter_number, products, _update_scalars
    )


def apply_step(
    configuration: AdmittedConfiguration,
    step_request: OptimizerStepRequest,
    device_operations: OptimizerStepDeviceOperations,
) -> OptimizerStepResult:
    """Apply one explicitly selected resident step after complete transaction authentication.

    The gradient registry's caller-owned batch identity must authenticate the actual input and
    target transaction; protocol composition derives it from those authenticated artifacts.
    """

    authenticated, occupied, product_request = _step_programs.prepare(
        step_request,
        lambda: authenticate_step(
            configuration,
            step_request.parameter_source,
            step_request.gradient_source,
            step_request.optimizer_state,
            step_request.freeze_selection,
        ),
    )
    product_receipt = _execute(device_operations, product_request)
    products = _authenticate_receipt(product_receipt, product_request, occupied)
    first_product, second_product = products
    advanced_products = (first_product, second_product)
    parameter_bindings: list[OptimizerParameterBinding] = []
    parameter_states: list[OptimizerParameterMomentState] = []
    for parameter_number, previous in enumerate(authenticated.state.parameter_states):
        request = _parameter_request(authenticated, parameter_number, advanced_products)
        receipt = _execute(device_operations, request)
        outputs = _authenticate_receipt(receipt, request, occupied)
        binding, moment_state = _step_publisher.parameter_outcome(
            authenticated.parameters.bindings[parameter_number].descriptor,
            previous,
            updated_parameter=outputs[0],
            receipt=receipt,
        )
        parameter_bindings.append(binding)
        parameter_states.append(moment_state)
    ages = _step_publisher.next_ages(authenticated.state.cohort_ages, product_receipt)
    return _step_publisher.publish(
        authenticated,
        parameter_bindings=tuple(parameter_bindings),
        parameter_states=tuple(parameter_states),
        ages=ages,
    )


__all__ = ["OptimizerStepRequest", "OptimizerStepResult", "apply_step"]
