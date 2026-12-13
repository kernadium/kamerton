"""Portable host-signature and occupied-storage checks over native optimizer state and bindings."""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeGuard, cast, final

from kamerton_python_shared.configuration.metadata import ParameterDescriptor
from kamerton_python_shared.data_type.storage import (
    ExpectedParameterShape,
    TensorViewClass,
    identical_view_owners,
    parameter_storage_matches,
)
from kamerton_python_shared.optimizer.state._custody_protocols import (
    StateStorageDescriptor,
    _BetaProductPair,
    _Binary32Moment,
    _BlockwiseMoment,
    _CodedErrorType,
    _DescribedMomentPair,
    _HeaderParameters,
    _IdentifiedCohortAges,
    _IdentifiedView,
    _IdentifiedViewOwner,
    _is_binary32_occupied,
    _MomentPair,
    _OccupiedMoment,
    _OccupiedOptimizerState,
    _ParameterMomentInventory,
    _SourceBinding,
    _StateHeader,
    _StateTensor,
)
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode
from kamerton_python_shared.optimizer.state.values import state_tensor_receipt_projection
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_MAXIMUM_UNSIGNED_64 = (1 << 64) - 1  # Contract: OPT-STATE-001 successful-apply counter.
# Every optimizer state tensor and parameter binding is a contiguous zero-offset row-major view.
_VIEW_CLASS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
# Native constructors reject invalid indices; a state tensor read that still fails part-way
# is refused as incomplete, with the engine's own typed refusal.
_INCOMPLETE_STATE_TENSOR_ERRORS = (AttributeError, IndexError, TypeError, ValueError)


def require_incrementable_update_count(
    update_count: int, refusal: Callable[[str], Exception]
) -> None:
    """Apply refuses the terminal uint64 count; persistence may still retain it."""

    if update_count == _MAXIMUM_UNSIGNED_64:
        raise refusal("optimizer update_count overflow would exceed uint64")


@final
@dataclass(frozen=True, slots=True, repr=False)
class CohortActivity:
    """OPT-AGE-001 activity: one byte per update cohort, 1 active and 0 frozen.

    The bytes are checked once, when the activity is built, and cannot change after. A step
    builds one activity per freeze selection and every request of the step carries that same
    object, so a later check is a type and length check, not a look at every cohort.
    """

    bits: bytes

    def __post_init__(self) -> None:
        if type(self.bits) is not bytes or self.bits.translate(None, b"\x00\x01"):
            raise ValueError("cohort activity holds one 0 or 1 byte per cohort")

    def __len__(self) -> int:
        return len(self.bits)

    def __repr__(self) -> str:
        return f"CohortActivity({len(self.bits)} cohorts, {self.bits.count(0)} frozen)"


@functools.lru_cache(maxsize=8)
def cohort_activity(count: int, frozen_cohorts: frozenset[int]) -> CohortActivity:
    """The activity of ``count`` cohorts with ``frozen_cohorts`` frozen.

    Cached by both values: a step reuses the activity while its selection is unchanged, and a
    changed selection or count builds a new one. Ordinals outside ``range(count)`` are ignored.
    """

    bits = bytearray(b"\x01" * count)
    for ordinal in frozen_cohorts:
        if 0 <= ordinal < count:
            bits[ordinal] = 0
    return CohortActivity(bytes(bits))


@dataclass(frozen=True, slots=True, kw_only=True)
class StepAdmissionFields[
    Configuration,
    Optimizer,
    Plan,
    Inventory,
    Parameters,
    Gradients,
    State,
    Freeze,
]:
    """Private unsealed preflight values; each native engine authenticates every field."""

    configuration: Configuration
    optimizer: Optimizer
    plan: Plan
    inventory: Inventory
    parameters: Parameters
    gradients: Gradients
    state: State
    freeze: Freeze
    cohort_activity: CohortActivity


def require_fresh_allocation_metadata[Identity](
    descriptor: StateStorageDescriptor[Identity],
    completion: tuple[object, object, object],
    mismatched_storage: Callable[[], bool],
    occupied: set[Identity],
    refusals: tuple[Callable[[str], Exception], Callable[[str], Exception]],
) -> None:
    """Read-only allocation custody; native callers retain receipt and storage admission."""

    completed, echoed_request, request = completion
    mismatch, aliasing = refusals
    if completed is not True or echoed_request is not request or mismatched_storage():
        raise mismatch("optimizer device receipt differs from its exact allocation request")
    identity = descriptor.storage_identity
    if identity in occupied:
        raise aliasing("optimizer state tensor does not own fresh storage")
    occupied.add(identity)


@dataclass(frozen=True, slots=True)
class ParameterBindingRefusals:
    error_type: type[Exception]
    mismatch: Callable[[str], Exception]


@dataclass(frozen=True, slots=True)
class StateHeaderReader[State]:
    """Common host header checks with native exact classes, variant comparison and custody read."""

    native_types: tuple[type[State], type[object]]
    retained_views: Callable[[State], tuple[object, ...]]
    refusal: Callable[[str], Exception]

    def require(
        self,
        state: State,
        parameters: _HeaderParameters,
        expected: tuple[Callable[[], OptimizerVariant], Callable[[], int]],
    ) -> int:
        state_type, age_type = self.native_types
        invalid = "optimizer state variant, generation, or inventory is invalid"
        if type(state) is not state_type:
            raise self.refusal(invalid)
        retained = self.retained_views(state)
        parameter_views = tuple(binding.tensor_view for binding in parameters.bindings)
        fields = cast(_StateHeader, state)
        variant, parameter_count = expected
        if (
            fields.optimizer_variant is not variant()
            or fields.parameter_generation_id != parameters.parameter_generation_id
            or _LOWER_SHA256.fullmatch(fields.parameter_generation_id) is None
            or not identical_view_owners(retained, parameter_views)
            or type(fields.parameter_states) is not tuple
            or len(fields.parameter_states) != parameter_count()
            or type(fields.cohort_ages) is not age_type
        ):
            raise self.refusal(invalid)
        count = fields.cohort_ages.update_count
        if type(count) is not int or not 0 <= count <= _MAXIMUM_UNSIGNED_64:
            raise self.refusal("optimizer update_count must fit uint64")
        # Apply's overflow refusal stays in the native caller at its original stage;
        # persistence may admit this terminal counter after the same header checks.
        return count


def require_parameter_moment_inventory[Moment, ExpectedMoment](
    actual: tuple[_ParameterMomentInventory[Moment], ...],
    expected: tuple[_ParameterMomentInventory[ExpectedMoment], ...],
    native_type: type[object],
    require_moment: Callable[[Moment, ExpectedMoment], None],
    refusal: Callable[[str], Exception],
) -> None:
    """Check ordered native parameter records before each caller's own moment validation."""

    for parameter, specification in zip(actual, expected, strict=True):
        if type(parameter) is not native_type or parameter.descriptor != specification.descriptor:
            raise refusal("optimizer parameter moment order differs from the graph plan")
        require_moment(parameter.first_moment, specification.first_moment)
        require_moment(parameter.second_moment, specification.second_moment)


@dataclass(frozen=True, slots=True)
class MomentReceiptFactory[Tensor, Receipt, Moment]:
    """Original receipt-output indexing; engines retain representation admission/constructors."""

    state_tensor: Callable[[Tensor, Receipt, int], Tensor]
    binary32_moment: Callable[[Tensor], Moment]
    blockwise_moment: Callable[[Tensor, Tensor], Moment]

    def binary32_pair(
        self,
        first: _Binary32Moment[Tensor],
        second: _Binary32Moment[Tensor],
        receipt: Receipt,
        first_output: int = 1,
    ) -> tuple[Moment, Moment]:
        return (
            self.binary32_moment(self.state_tensor(first.values, receipt, first_output)),
            self.binary32_moment(self.state_tensor(second.values, receipt, first_output + 1)),
        )

    def blockwise_pair(
        self,
        first: _BlockwiseMoment[Tensor],
        second: _BlockwiseMoment[Tensor],
        receipt: Receipt,
        first_output: int = 1,
    ) -> tuple[Moment, Moment]:
        return (
            self.blockwise_moment(
                self.state_tensor(first.moment_code, receipt, first_output),
                self.state_tensor(first.moment_scale, receipt, first_output + 1),
            ),
            self.blockwise_moment(
                self.state_tensor(second.moment_code, receipt, first_output + 2),
                self.state_tensor(second.moment_scale, receipt, first_output + 3),
            ),
        )


_IdentifiedBinding = _IdentifiedViewOwner
_IdentifiedStateTensor = _IdentifiedViewOwner


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateTypes[
    View: _IdentifiedView[object],
    Tensor: _IdentifiedViewOwner[object],
    Receipt,
    Moment,
]:
    """Named native moment constructors, receipt projection, view class and error factory."""

    binary32_moment: Callable[[Tensor], Moment]
    blockwise_moment: Callable[[Tensor, Tensor], Moment]
    state_tensor: Callable[[Tensor, Receipt, int], Tensor]
    view_type: type[View]
    error_type: type[Exception]
    build_error: Callable[[OptimizerStateErrorCode, str], Exception]

    @staticmethod
    def bind[
        BoundView: _IdentifiedView[object],
        BoundTensor: _IdentifiedViewOwner[object],
        BoundReceipt,
        BoundMoment,
        Shape,
        DataType,
    ](
        *,
        binary32_moment: Callable[[BoundTensor], BoundMoment],
        blockwise_moment: Callable[[BoundTensor, BoundTensor], BoundMoment],
        state_tensor: Callable[[str, Shape, DataType, BoundReceipt, int], BoundTensor],
        view_type: type[BoundView],
        error_type: type[Exception],
    ) -> OptimizerStateTypes[BoundView, BoundTensor, BoundReceipt, BoundMoment]:
        """Bind an engine's raw state-tensor constructor into a uniform receipt projection."""

        return OptimizerStateTypes(
            binary32_moment=binary32_moment,
            blockwise_moment=blockwise_moment,
            state_tensor=state_tensor_receipt_projection(state_tensor),
            view_type=view_type,
            error_type=error_type,
            build_error=cast(_CodedErrorType, error_type),
        )

    def _is_binary32(self, candidate: object) -> TypeGuard[_Binary32Moment[Tensor]]:
        return type(candidate) is self.binary32_moment

    def _is_blockwise(self, candidate: object) -> TypeGuard[_BlockwiseMoment[Tensor]]:
        return type(candidate) is self.blockwise_moment

    def moment_factory(self) -> MomentReceiptFactory[Tensor, Receipt, Moment]:
        return MomentReceiptFactory(self.state_tensor, self.binary32_moment, self.blockwise_moment)

    def next_cohort_ages[Ages](
        self,
        age_type: Callable[[Tensor, Tensor, int], Ages],
        ages: _BetaProductPair[Tensor],
        receipt: Receipt,
    ) -> Ages:
        """Project both updated cohort beta products and increment the successful-apply count."""

        return age_type(
            self.state_tensor(ages.first_beta_product, receipt, 0),
            self.state_tensor(ages.second_beta_product, receipt, 1),
            ages.update_count + 1,
        )

    def next_moments(
        self, previous: _MomentPair[Moment], receipt: Receipt
    ) -> tuple[Moment, Moment]:
        """Project one updated moment pair or refuse representation drift consistently."""

        first, second = previous.first_moment, previous.second_moment
        factory = self.moment_factory()
        if self._is_binary32(first) and self._is_binary32(second):
            return factory.binary32_pair(first, second, receipt)
        if self._is_blockwise(first) and self._is_blockwise(second):
            return factory.blockwise_pair(first, second, receipt)
        raise self.build_error(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optimizer moment pair changed representation during apply",
        )

    def reset_binary32_moments(
        self, previous: _MomentPair[Moment], receipt: Receipt
    ) -> tuple[Moment, Moment]:
        """Project one reset binary32 moment pair starting at receipt output 0."""

        first, second = previous.first_moment, previous.second_moment
        if not self._is_binary32(first) or not self._is_binary32(second):
            raise self.build_error(
                OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
                "optimizer reset binary32 moment pair changed representation",
            )
        return self.moment_factory().binary32_pair(first, second, receipt, first_output=0)

    def reset_binary32_state[Descriptor, ParameterState](
        self,
        parameter_state_type: Callable[[Descriptor, Moment, Moment], ParameterState],
    ) -> Callable[[_DescribedMomentPair[Descriptor, Moment], Receipt], ParameterState]:
        """Bind a typed binary32 parameter-state updater for reset receipt output 0."""

        def update(
            previous: _DescribedMomentPair[Descriptor, Moment], receipt: Receipt
        ) -> ParameterState:
            first, second = self.reset_binary32_moments(previous, receipt)
            return parameter_state_type(previous.descriptor, first, second)

        return update


def occupied_optimizer_storage[Identity](
    bindings: Iterable[_IdentifiedViewOwner[Identity]],
    state: _OccupiedOptimizerState[Identity, _OccupiedMoment[Identity]],
    *,
    binary32_type: object,
) -> set[Identity]:
    """Collect live storage identities across bindings, parameter moments and beta products."""

    occupied = {binding.tensor_view.descriptor.storage_identity for binding in bindings}
    for parameter_state in state.parameter_states:
        for moment in (parameter_state.first_moment, parameter_state.second_moment):
            if _is_binary32_occupied(moment, binary32_type):
                occupied.add(moment.values.tensor_view.descriptor.storage_identity)
            else:
                occupied.add(moment.moment_code.tensor_view.descriptor.storage_identity)
                occupied.add(moment.moment_scale.tensor_view.descriptor.storage_identity)
    occupied.add(state.cohort_ages.first_beta_product.tensor_view.descriptor.storage_identity)
    occupied.add(state.cohort_ages.second_beta_product.tensor_view.descriptor.storage_identity)
    return occupied


@dataclass(frozen=True, slots=True)
class StateTensorScope:
    canonical_name: str
    shape: tuple[int, ...]
    element_dtype: object
    occupied: set[object]


@dataclass(frozen=True, slots=True)
class StateTensorReader[Tensor: _StateTensor]:
    tensor_type: type[Tensor]
    error_type: type[Exception]
    refusal: Callable[[str], Exception]

    def require_named(
        self,
        actual: Tensor,
        *,
        canonical_name: str,
        shape: tuple[int, ...],
        element_dtype: object,
        occupied: set[object],
    ) -> None:
        self.require(actual, StateTensorScope(canonical_name, shape, element_dtype, occupied))

    def require(self, actual: Tensor, scope: StateTensorScope) -> None:
        """Native callers choose the exact tensor class, their error type and their refusal."""

        try:
            view = actual.tensor_view
            descriptor = view.descriptor
            if (
                type(actual) is not self.tensor_type
                or actual.canonical_name != scope.canonical_name
                or actual.shape.dimensions != scope.shape
                or actual.element_dtype is not scope.element_dtype
                or descriptor.shape_dimensions != scope.shape
                or descriptor.storage_extent_elements != actual.shape.checked_element_count
                or descriptor.element_dtype is not scope.element_dtype
                or descriptor.view_class is not _VIEW_CLASS
                or descriptor.storage_identity in scope.occupied
            ):
                raise self.refusal(
                    f"optimizer state tensor {scope.canonical_name} differs from its inventory"
                )
            scope.occupied.add(descriptor.storage_identity)
        except self.error_type:
            raise
        except _INCOMPLETE_STATE_TENSOR_ERRORS as error:
            raise self.refusal(
                f"optimizer state tensor {scope.canonical_name} is incomplete"
            ) from error


@dataclass(frozen=True, slots=True)
class ParameterBindingReader[Descriptor, Binding, Identity]:
    binding_type: type[Binding]
    read_storage: Callable[[Binding], StateStorageDescriptor[Identity]]
    read_parameter: Callable[[Binding], Descriptor]
    read_shape: Callable[[Descriptor], ExpectedParameterShape]
    read_name: Callable[[Descriptor], str]
    element_dtype: object
    error_type: type[Exception]
    refusal: Callable[[str], Exception]

    def require_pair(
        self,
        expected: tuple[Descriptor, ...],
        parameters: tuple[Binding, ...],
        gradients: tuple[Binding, ...],
    ) -> tuple[set[Identity], set[Identity]]:
        """Admit both inventories in order, then enforce their original disjointness rule."""

        parameter_identities = self.require(expected, parameters, "parameter")
        gradient_identities = self.require(expected, gradients, "gradient")
        if not parameter_identities.isdisjoint(gradient_identities):
            raise self.refusal("parameters and gradients must not alias storage")
        return parameter_identities, gradient_identities

    def require_source(
        self,
        expected: tuple[Descriptor, ...],
        bindings: tuple[Binding, ...],
        incomplete: Callable[[str], Exception],
    ) -> None:
        """Keep create-state's distinct signature/alias messages and original duck-field reads."""

        identities: set[Identity] = set()
        try:
            for descriptor, binding in zip(expected, bindings, strict=True):
                actual = self.read_storage(binding)
                if self.read_parameter(binding) != descriptor or not parameter_storage_matches(
                    actual, self.read_shape(descriptor), self.element_dtype, _VIEW_CLASS
                ):
                    raise self.refusal(
                        f"{self.read_name(descriptor)} differs from the optimizer parameter plan"
                    )
                identity = actual.storage_identity
                if identity in identities:
                    raise self.refusal("optimizer parameter source contains aliased storage")
                identities.add(identity)
        except self.error_type:
            raise
        except (AttributeError, TypeError, ValueError) as error:
            raise incomplete("optimizer parameter bindings are incomplete") from error

    def require(
        self, expected: tuple[Descriptor, ...], bindings: tuple[Binding, ...], role: str
    ) -> set[Identity]:
        if type(bindings) is not tuple or len(bindings) != len(expected):
            raise self.refusal(f"{role} count differs from the graph parameter plan")
        identities: set[Identity] = set()
        try:
            for descriptor, binding in zip(expected, bindings, strict=True):
                actual = self.read_storage(binding)
                if (
                    type(binding) is not self.binding_type
                    or self.read_parameter(binding) != descriptor
                    or not parameter_storage_matches(
                        actual, self.read_shape(descriptor), self.element_dtype, _VIEW_CLASS
                    )
                    or actual.storage_identity in identities
                ):
                    raise self.refusal(
                        f"{role} {self.read_name(descriptor)} differs from the graph plan"
                    )
                identities.add(actual.storage_identity)
        except self.error_type:
            raise
        except (AttributeError, TypeError, ValueError) as error:
            raise self.refusal(f"{role} bindings are incomplete") from error
        return identities


def parameter_binding_reader[Binding: _SourceBinding[ParameterDescriptor]](
    binding_type: type[Binding],
    element_dtype: object,
    failures: ParameterBindingRefusals,
) -> ParameterBindingReader[ParameterDescriptor, Binding, object]:
    """Bind the unchanged static descriptor/view/name projection to an exact native selector."""

    return ParameterBindingReader(
        binding_type,
        lambda binding: binding.tensor_view.descriptor,
        lambda binding: binding.descriptor,
        lambda descriptor: descriptor.shape,
        lambda descriptor: descriptor.name.canonical_name,
        element_dtype,
        failures.error_type,
        failures.mismatch,
    )


__all__ = [
    "CohortActivity",
    "MomentReceiptFactory",
    "OptimizerStateTypes",
    "ParameterBindingReader",
    "ParameterBindingRefusals",
    "StateHeaderReader",
    "StateStorageDescriptor",
    "StateTensorReader",
    "StateTensorScope",
    "StepAdmissionFields",
    "_Binary32Moment",
    "_IdentifiedBinding",
    "_IdentifiedCohortAges",
    "_IdentifiedStateTensor",
    "_IdentifiedView",
    "_MomentPair",
    "_OccupiedMoment",
    "cohort_activity",
    "occupied_optimizer_storage",
    "parameter_binding_reader",
    "require_fresh_allocation_metadata",
    "require_incrementable_update_count",
    "require_parameter_moment_inventory",
]
