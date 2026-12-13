"""Failure-atomic device-resident python_jax AdamW apply composition."""

from dataclasses import dataclass, replace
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

from kamerton_jax.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapeDescriptor,
    TensorShape,
)
from kamerton_jax.data_type import TensorView

from .errors import OptimizerDeviceOperationError, OptimizerStateError, OptimizerStateErrorCode
from .freeze import ALL_COHORTS_ACTIVE, FreezeSelection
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

_POST_APPLY_GENERATION_DOMAIN = b"kamerton:python_jax:optimizer-apply-generation:v1\x00"


_program_receipt_reader = ProgramReceiptReader[TensorView, object](
    TensorView,
    lambda view: view.descriptor,
    ProgramReceiptRefusals(
        OptimizerStateError,
        partial(OptimizerStateError, OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH),
        partial(OptimizerStateError, OptimizerStateErrorCode.OUTPUT_ALIASING),
    ),
    retain_checked_identity=False,
)


def _refuse(code: OptimizerStateErrorCode, message: str) -> Never:
    raise OptimizerStateError(code, message)


@final
@dataclass(frozen=True, slots=True)
class OptimizerStepRequest(
    StepRequestFields[OptimizerParameterSource, OptimizerGradientSource, OptimizerState]
):
    """Bind consumed transaction authorities without defining a wire grammar."""

    freeze_selection: FreezeSelection = ALL_COHORTS_ACTIVE


@final
@dataclass(frozen=True, slots=True)
class OptimizerStepResult(StepResultFields[OptimizerParameterSnapshot, OptimizerState]):
    """Publish a complete fresh parameter snapshot and matching optimizer state."""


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


def _authenticate_receipt(
    receipt: ExecutedOptimizerProgramReceipt,
    request: OptimizerProgramRequest,
    occupied: set[object],
) -> tuple[TensorView, ...]:
    return _program_receipt_reader.authenticate(receipt, request, occupied)


def _execute_transaction(
    operations: OptimizerStepDeviceOperations,
    products: AdvanceCohortProductsRequest,
    templates: tuple[AdamW32ParameterRequest | HybridBlockwiseParameterRequest, ...],
) -> tuple[ExecutedOptimizerProgramReceipt, ...]:
    try:
        receipts = operations.execute_optimizer_transaction(products, templates)
    except (AttributeError, MemoryError, OptimizerDeviceOperationError, RuntimeError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
            "optimizer collective device transaction failed",
        ) from error
    if (
        type(receipts) is not tuple
        or len(receipts) != len(templates) + 1
        or any(type(receipt) is not ExecutedOptimizerProgramReceipt for receipt in receipts)
    ):
        _refuse(
            OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH,
            "optimizer transaction returned a foreign or incomplete receipt inventory",
        )
    return receipts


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
    binary32_mismatch_message="binary32 program requires two binary32 moments",
    hybrid_mismatch_message="hybrid program requires two blockwise q8 moments",
    activity_first=False,
    scalar_timing=StepScalarTiming.BEFORE_MOMENT_DISPATCH,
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
    generation_order=ApplyGenerationOrder.UPDATE_COUNT_FIRST,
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
    configuration: ConfigurationRecord,
    step_request: OptimizerStepRequest,
    device_operations: OptimizerStepDeviceOperations,
) -> OptimizerStepResult:
    """Apply one resident step after complete transaction and freeze authentication."""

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
    templates = tuple(
        _parameter_request(
            authenticated,
            number,
            (product_request.first_beta_product, product_request.second_beta_product),
        )
        for number in range(len(authenticated.state.parameter_states))
    )
    receipts = _execute_transaction(device_operations, product_request, templates)
    product_receipt = receipts[0]
    products = _authenticate_receipt(product_receipt, product_request, occupied)
    ages = _step_publisher.next_ages(authenticated.state.cohort_ages, product_receipt)
    parameter_bindings: list[OptimizerParameterBinding] = []
    parameter_states: list[OptimizerParameterMomentState] = []
    for number, previous in enumerate(authenticated.state.parameter_states):
        request = replace(
            templates[number], first_beta_product=products[0], second_beta_product=products[1]
        )
        receipt = receipts[number + 1]
        if receipt.request != request:
            _refuse(
                OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH,
                "optimizer transaction request differs from its exact advanced-product recipe",
            )
        request = receipt.request
        outputs = _authenticate_receipt(receipt, request, occupied)
        binding, moment_state = _step_publisher.parameter_outcome(
            authenticated.parameters.bindings[number].descriptor,
            previous,
            updated_parameter=outputs[0],
            receipt=receipt,
        )
        parameter_bindings.append(binding)
        parameter_states.append(moment_state)
    return _step_publisher.publish(
        authenticated,
        parameter_bindings=tuple(parameter_bindings),
        parameter_states=tuple(parameter_states),
        ages=ages,
    )


__all__ = ["OptimizerStepRequest", "OptimizerStepResult", "apply_step"]
