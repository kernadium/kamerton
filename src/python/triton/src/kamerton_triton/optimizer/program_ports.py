"""Optimizer-owned static device-program requests and completion receipts."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, final

from kamerton_python_shared.optimizer.program.metadata import (
    AdvanceCohortRequestFields,
    OptimizerProgramBoundary,
    ParameterUpdateScalarValues,
    ValidatedProgramOutputSpecFields,
)
from kamerton_python_shared.optimizer.program.parameter_requests import (
    AdamWParameterRequestFields,
    HybridParameterRequestFields,
)
from kamerton_python_shared.optimizer.program.receipts import ExecutedUpdateProgramReceipt
from kamerton_python_shared.optimizer.state.custody import CohortActivity

from kamerton_triton.configuration import TensorShape
from kamerton_triton.data_type import ElementDataType, TensorView

from .errors import OptimizerDeviceOperationError
from .freeze import require_cohort_activity


class OptimizerProgramIdentity(StrEnum):
    """Closed python_triton adapter labels, not public protocol tokens.

    ``advance_cohort_products`` names the Triton pointer-based program; JAX's
    separately closed ``advance_all`` label does not change their freeze semantics.
    """

    ADVANCE_COHORT_PRODUCTS = "advance_cohort_products"
    ADAMW32_PARAMETER = "adamw32_parameter"
    HYBRID_BLOCKWISE_PARAMETER = "hybrid_blockwise_parameter"


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerProgramOutputSpec(ValidatedProgramOutputSpecFields[TensorShape, ElementDataType]):
    """Describe one exact fresh output of a statically named optimizer program."""

    _output_dtypes = (ElementDataType.FP32, ElementDataType.UINT8)
    _output_error = OptimizerDeviceOperationError


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterUpdateScalars(ParameterUpdateScalarValues):
    """Carry optimizer-owned fp32 values and OPT-AGE-001 element-to-cohort addressing."""

    _scalar_error = OptimizerDeviceOperationError


_STEP_BOUNDARY = OptimizerProgramBoundary(
    view_type=TensorView,
    output_spec=OptimizerProgramOutputSpec,
    scalar_type=ParameterUpdateScalars,
    authenticate_activity=require_cohort_activity,
    advance_identity=OptimizerProgramIdentity.ADVANCE_COHORT_PRODUCTS,
    adamw32_identity=OptimizerProgramIdentity.ADAMW32_PARAMETER,
    hybrid_identity=OptimizerProgramIdentity.HYBRID_BLOCKWISE_PARAMETER,
)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class AdvanceCohortProductsRequest(
    AdvanceCohortRequestFields[TensorView, OptimizerProgramIdentity, OptimizerProgramOutputSpec]
):
    """Advance active resident OPT-AGE-001 products and preserve every frozen entry.

    Activity is required because the Triton program reads an explicit device metadata
    pointer. Ordinary apply supplies one authenticated bit per cohort; empty is refused.
    """

    cohort_activity: CohortActivity
    _program_boundary = _STEP_BOUNDARY
    _non_finite_beta = "cohort-product beta values must be finite floats"
    _out_of_domain_beta = "cohort-product beta values are outside OPT-STATE-001"


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class AdamW32ParameterRequest(
    AdamWParameterRequestFields[
        TensorView,
        TensorShape,
        ParameterUpdateScalars,
        OptimizerProgramIdentity,
        OptimizerProgramOutputSpec,
    ]
):
    """Update one fp32-moment parameter through the fixed python_triton AdamW program."""

    cohort_activity: CohortActivity
    _program_boundary = _STEP_BOUNDARY


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class HybridBlockwiseParameterRequest(
    HybridParameterRequestFields[
        TensorView,
        TensorShape,
        ParameterUpdateScalars,
        OptimizerProgramIdentity,
        OptimizerProgramOutputSpec,
    ]
):
    """Update one q8-moment parameter through the fixed python_triton blockwise program."""

    cohort_activity: CohortActivity
    _program_boundary = _STEP_BOUNDARY


type OptimizerProgramRequest = (
    AdvanceCohortProductsRequest | AdamW32ParameterRequest | HybridBlockwiseParameterRequest
)

_RECEIPT_TOKEN = object()


@final
class ExecutedOptimizerProgramReceipt(
    ExecutedUpdateProgramReceipt[OptimizerProgramRequest, TensorView],
    accept_token=lambda token: token is _RECEIPT_TOKEN,
):
    """Retain complete fresh program outputs and their private adapter owners."""

    __slots__ = ()


_complete_optimizer_program = ExecutedOptimizerProgramReceipt._bind_sealer(_RECEIPT_TOKEN)


class OptimizerStepDeviceOperations(Protocol):
    """Execute only the optimizer-owned statically named python_triton program set."""

    def execute_optimizer_program(
        self, request: OptimizerProgramRequest
    ) -> ExecutedOptimizerProgramReceipt:
        """Return complete synchronized fresh outputs or fail without publication."""
        ...


__all__ = [
    "AdamW32ParameterRequest",
    "AdvanceCohortProductsRequest",
    "ExecutedOptimizerProgramReceipt",
    "HybridBlockwiseParameterRequest",
    "OptimizerProgramIdentity",
    "OptimizerProgramOutputSpec",
    "OptimizerProgramRequest",
    "OptimizerStepDeviceOperations",
    "ParameterUpdateScalars",
]
