"""Immutable device-resident OPT-STATE-001 structures for python_jax."""

import re
from dataclasses import dataclass
from typing import final

from kamerton_python_shared.optimizer.state.custody import OptimizerStateTypes
from kamerton_python_shared.optimizer.state.persisted_values import ordered_moment_storage
from kamerton_python_shared.optimizer.state.values import (
    Binary32MomentFields,
    BlockwiseMomentFields,
    CohortAgeFields,
    OptimizerStateFields,
    ParameterMomentFields,
    StateTensorFields,
)

from kamerton_jax.configuration import OptimizerVariant, ParameterShapeDescriptor, TensorShape
from kamerton_jax.data_type import ElementDataType, TensorView

from .errors import OptimizerStateError
from .ports import MaterializedUniformViewReceipt, UploadedStateViewReceipt
from .program_ports import ExecutedOptimizerProgramReceipt
from .reset_program_ports import ExecutedOptimizerResetProgramReceipt
from .state_identity import OptimizerStateIdentity

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_MAXIMUM_UNSIGNED_64 = (1 << 64) - 1
type OptimizerStateTensorReceipt = (
    ExecutedOptimizerProgramReceipt
    | ExecutedOptimizerResetProgramReceipt
    | MaterializedUniformViewReceipt
    | UploadedStateViewReceipt
)


@final
@dataclass(frozen=True, slots=True)
class OptimizerStateTensor(
    StateTensorFields[TensorShape, ElementDataType, OptimizerStateTensorReceipt]
):
    """Own one named tensor through a completed device receipt."""

    def __post_init__(self) -> None:
        self._require_metadata(TensorShape, ElementDataType)
        receipt = self._receipt
        if (
            type(receipt) is MaterializedUniformViewReceipt
            or type(receipt) is UploadedStateViewReceipt
        ):
            if self._output_index != 0:
                raise TypeError("direct state receipt has exactly one output")
            view = receipt.tensor_view
        elif type(receipt) in (
            ExecutedOptimizerProgramReceipt,
            ExecutedOptimizerResetProgramReceipt,
        ):
            if self._output_index >= len(receipt.tensor_views):
                raise TypeError("optimizer reset state output index is invalid")
            view = receipt.tensor_views[self._output_index]
        else:
            raise TypeError("optimizer state tensor requires a completed device receipt")
        if (
            receipt.completed is not True
            or view.descriptor.shape_dimensions != self.shape.dimensions
            or view.descriptor.storage_extent_elements != self.shape.checked_element_count
            or view.descriptor.element_dtype is not self.element_dtype
        ):
            raise TypeError("optimizer state tensor differs from its completed receipt")

    @property
    def tensor_view(self) -> TensorView:
        if type(self._receipt) is MaterializedUniformViewReceipt:
            return self._receipt.tensor_view
        if type(self._receipt) is UploadedStateViewReceipt:
            return self._receipt.tensor_view
        return self._receipt.tensor_views[self._output_index]


@final
@dataclass(frozen=True, slots=True)
class Binary32MomentState(Binary32MomentFields[OptimizerStateTensor]):
    """Store one logical moment directly as fp32 device values."""

    def __post_init__(self) -> None:
        if (
            type(self.values) is not OptimizerStateTensor
            or self.values.element_dtype is not ElementDataType.FP32
        ):
            raise TypeError("binary32 moment requires one fp32 state tensor")


@final
@dataclass(frozen=True, slots=True)
class BlockwiseQ8MomentState(BlockwiseMomentFields[OptimizerStateTensor]):
    """Store one logical moment as uint8 codes with fp32 block scales."""

    def __post_init__(self) -> None:
        if (
            type(self.moment_code) is not OptimizerStateTensor
            or type(self.moment_scale) is not OptimizerStateTensor
            or self.moment_code.element_dtype is not ElementDataType.UINT8
            or self.moment_scale.element_dtype is not ElementDataType.FP32
        ):
            raise TypeError("blockwise q8 moment requires uint8 codes and fp32 scales")


type OptimizerMomentState = Binary32MomentState | BlockwiseQ8MomentState


@final
@dataclass(frozen=True, slots=True)
class OptimizerParameterMomentState(
    ParameterMomentFields[ParameterShapeDescriptor, OptimizerMomentState]
):
    """Own both raw moments for one canonical graph parameter."""

    def __post_init__(self) -> None:
        if (
            type(self.descriptor) is not ParameterShapeDescriptor
            or type(self.first_moment) not in (Binary32MomentState, BlockwiseQ8MomentState)
            or type(self.second_moment) is not type(self.first_moment)
        ):
            raise TypeError("parameter moment state differs from its closed representation")


@final
@dataclass(frozen=True, slots=True)
class UpdateCohortAgeState(CohortAgeFields[OptimizerStateTensor]):
    """Own device numeric ages and host successful-apply receipt metadata."""

    def __post_init__(self) -> None:
        products = (self.first_beta_product, self.second_beta_product)
        if any(
            type(product) is not OptimizerStateTensor
            or product.element_dtype is not ElementDataType.FP32
            for product in products
        ):
            raise TypeError("optimizer age requires two fp32 device tensors")
        if type(self.update_count) is not int or not 0 <= self.update_count <= _MAXIMUM_UNSIGNED_64:
            raise TypeError("optimizer update_count must be an exact unsigned-64 integer")


@final
@dataclass(frozen=True, slots=True)
class OptimizerState(
    OptimizerStateFields[
        OptimizerVariant,
        OptimizerParameterMomentState,
        UpdateCohortAgeState,
        TensorView,
        OptimizerStateIdentity,
    ]
):
    """Publish one complete variant-tagged state bound to a parameter generation."""

    def __post_init__(self) -> None:
        if type(self.identity) is not OptimizerStateIdentity:
            raise TypeError("optimizer state lacks its exact continuation identity")
        OptimizerStateIdentity(self.identity.configuration_sha256, self.identity.compatibility)
        if type(self.optimizer_variant) is not OptimizerVariant:
            raise TypeError("optimizer state variant is outside OPT-STATE-001")
        if self.identity.compatibility.optimizer_variant != self.optimizer_variant.wire_value:
            raise TypeError("optimizer state continuation identity disagrees with its variant")
        if type(self.parameter_states) is not tuple or any(
            type(state) is not OptimizerParameterMomentState for state in self.parameter_states
        ):
            raise TypeError("optimizer parameter states must be an immutable exact tuple")
        if type(self.cohort_ages) is not UpdateCohortAgeState:
            raise TypeError("optimizer state lacks its exact cohort age")
        if (
            type(self.parameter_generation_id) is not str
            or _LOWER_SHA256.fullmatch(self.parameter_generation_id) is None
        ):
            raise TypeError("optimizer state parameter generation must be lowercase SHA-256")
        if (
            type(self._parameter_views) is not tuple
            or not self._parameter_views
            or any(type(view) is not TensorView for view in self._parameter_views)
        ):
            raise TypeError("optimizer state lacks its exact retained parameter views")


def _moment_tensor(moment: OptimizerMomentState) -> tuple[OptimizerStateTensor, ...]:
    if type(moment) is Binary32MomentState:
        return (moment.values,)
    return moment.moment_code, moment.moment_scale


_OPTIMIZER_STATE_TYPES: OptimizerStateTypes[
    TensorView, OptimizerStateTensor, OptimizerStateTensorReceipt, OptimizerMomentState
] = OptimizerStateTypes.bind(
    binary32_moment=Binary32MomentState,
    blockwise_moment=BlockwiseQ8MomentState,
    state_tensor=OptimizerStateTensor,
    view_type=TensorView,
    error_type=OptimizerStateError,
)


def state_tensor_views(state: OptimizerState) -> tuple[TensorView, ...]:
    """Return borrowed numerical state views in canonical inventory order."""

    tensors = ordered_moment_storage(
        state.parameter_states,
        _moment_tensor,
        state.cohort_ages.first_beta_product,
        state.cohort_ages.second_beta_product,
    )
    return tuple(tensor.tensor_view for tensor in tensors)


def _retained_parameter_views(state: OptimizerState) -> tuple[TensorView, ...]:
    """Return the process-local parameter owners joined to this optimizer state."""

    if type(state) is not OptimizerState:
        raise TypeError("optimizer state must be exact")
    return state._parameter_views


__all__ = [
    "Binary32MomentState",
    "BlockwiseQ8MomentState",
    "OptimizerMomentState",
    "OptimizerParameterMomentState",
    "OptimizerState",
    "OptimizerStateTensor",
    "UpdateCohortAgeState",
]
