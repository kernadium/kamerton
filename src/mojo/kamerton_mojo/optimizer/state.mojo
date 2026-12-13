"""Privately owned immutable OPT-STATE-001 fresh-state structures."""

from std.collections import List

from kamerton_mojo.configuration import (
    OptimizerVariant,
    ParameterShapeDescriptor,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError


@fieldwise_init
struct OptimizerMomentKind(Equatable, ImplicitlyCopyable):
    """One closed Adam moment role."""

    var _code: UInt8

    comptime first = OptimizerMomentKind(_code=0)
    comptime second = OptimizerMomentKind(_code=1)

    def identifier(self) -> String:
        return "first" if self == Self.first else "second"


@fieldwise_init
struct OptimizerMomentStorageKind(Equatable, ImplicitlyCopyable):
    """One closed between-step moment representation."""

    var _code: UInt8

    comptime fp32 = OptimizerMomentStorageKind(_code=0)
    comptime blockwise_q8 = OptimizerMomentStorageKind(_code=1)

    def identifier(self) -> String:
        return "fp32" if self == Self.fp32 else "blockwise_q8"


@fieldwise_init
struct OptimizerMomentStorage(Movable):
    """One fresh logical moment in its required between-step representation."""

    var _storage_kind: OptimizerMomentStorageKind
    var _moment_kind: OptimizerMomentKind
    var _fp32_bits: List[UInt32]
    var _q8_codes: List[UInt8]
    var _q8_scale_bits: List[UInt32]

    def storage_kind(self) -> OptimizerMomentStorageKind:
        return self._storage_kind

    def moment_kind(self) -> OptimizerMomentKind:
        return self._moment_kind

    def fp32_bits(self) raises OptimizerStateError -> List[UInt32]:
        if self._storage_kind != OptimizerMomentStorageKind.fp32:
            raise OptimizerStateError.state_representation_mismatch
        return self._fp32_bits.copy()

    def q8_codes(self) raises OptimizerStateError -> List[UInt8]:
        if self._storage_kind != OptimizerMomentStorageKind.blockwise_q8:
            raise OptimizerStateError.state_representation_mismatch
        return self._q8_codes.copy()

    def q8_scale_bits(self) raises OptimizerStateError -> List[UInt32]:
        if self._storage_kind != OptimizerMomentStorageKind.blockwise_q8:
            raise OptimizerStateError.state_representation_mismatch
        return self._q8_scale_bits.copy()


@fieldwise_init
struct OptimizerParameterMomentState(Movable):
    """Complete first and second moment state for one canonical parameter."""

    var _descriptor: ParameterShapeDescriptor
    var _first_moment: OptimizerMomentStorage
    var _second_moment: OptimizerMomentStorage

    def canonical_name(self) -> String:
        return self._descriptor.canonical_name()

    def shape(self) raises OptimizerStateError -> List[UInt64]:
        try:
            return self._descriptor.shape().dimensions()
        except _:
            raise OptimizerStateError.parameter_plan_mismatch

    def moment_storage_kind(
        self, moment_kind: OptimizerMomentKind
    ) -> OptimizerMomentStorageKind:
        if moment_kind == OptimizerMomentKind.first:
            return self._first_moment.storage_kind()
        return self._second_moment.storage_kind()

    def moment_fp32_bits(
        self, moment_kind: OptimizerMomentKind
    ) raises OptimizerStateError -> List[UInt32]:
        if moment_kind == OptimizerMomentKind.first:
            return self._first_moment.fp32_bits()
        return self._second_moment.fp32_bits()

    def moment_q8_codes(
        self, moment_kind: OptimizerMomentKind
    ) raises OptimizerStateError -> List[UInt8]:
        if moment_kind == OptimizerMomentKind.first:
            return self._first_moment.q8_codes()
        return self._second_moment.q8_codes()

    def moment_q8_scale_bits(
        self, moment_kind: OptimizerMomentKind
    ) raises OptimizerStateError -> List[UInt32]:
        if moment_kind == OptimizerMomentKind.first:
            return self._first_moment.q8_scale_bits()
        return self._second_moment.q8_scale_bits()


struct UpdateCohortAgeState(Movable):
    """Dense OPT-AGE-001 products plus the non-correction update receipt."""

    var _first_beta_product_bits: List[UInt32]
    var _second_beta_product_bits: List[UInt32]
    var _update_count: UInt64

    def __init__(
        out self,
        var first_beta_product_bits: List[UInt32],
        var second_beta_product_bits: List[UInt32],
        update_count: UInt64,
    ):
        self._first_beta_product_bits = first_beta_product_bits^
        self._second_beta_product_bits = second_beta_product_bits^
        self._update_count = update_count

    def cohort_count(self) -> UInt64:
        return UInt64(len(self._first_beta_product_bits))

    def product_bits_at(
        self, moment_kind: OptimizerMomentKind, cohort_ordinal: UInt64
    ) raises OptimizerStateError -> UInt32:
        if cohort_ordinal >= self.cohort_count():
            raise OptimizerStateError.index_out_of_range
        if moment_kind == OptimizerMomentKind.first:
            return self._first_beta_product_bits[Int(cohort_ordinal)]
        return self._second_beta_product_bits[Int(cohort_ordinal)]

    def update_count(self) -> UInt64:
        return self._update_count


@fieldwise_init
struct OptimizerState(Movable):
    """Complete tagged state bound to one authenticated parameter generation."""

    var _optimizer_variant: OptimizerVariant
    var _parameter_states: List[OptimizerParameterMomentState]
    var _cohort_ages: UpdateCohortAgeState
    var _parameter_generation_id: String

    def optimizer_variant(self) -> OptimizerVariant:
        return self._optimizer_variant

    def parameter_generation_id(self) -> String:
        return self._parameter_generation_id

    def parameter_state_count(self) -> UInt64:
        return UInt64(len(self._parameter_states))

    def parameter_name_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> String:
        if parameter_index >= self.parameter_state_count():
            raise OptimizerStateError.index_out_of_range
        return self._parameter_states[Int(parameter_index)].canonical_name()

    def parameter_shape_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> List[UInt64]:
        if parameter_index >= self.parameter_state_count():
            raise OptimizerStateError.index_out_of_range
        return self._parameter_states[Int(parameter_index)].shape()

    def moment_storage_kind_at(
        self,
        parameter_index: UInt64,
        moment_kind: OptimizerMomentKind,
    ) raises OptimizerStateError -> OptimizerMomentStorageKind:
        if parameter_index >= self.parameter_state_count():
            raise OptimizerStateError.index_out_of_range
        return self._parameter_states[Int(parameter_index)].moment_storage_kind(
            moment_kind
        )

    def moment_fp32_bits_at(
        self,
        parameter_index: UInt64,
        moment_kind: OptimizerMomentKind,
    ) raises OptimizerStateError -> List[UInt32]:
        if parameter_index >= self.parameter_state_count():
            raise OptimizerStateError.index_out_of_range
        return self._parameter_states[Int(parameter_index)].moment_fp32_bits(
            moment_kind
        )

    def moment_q8_codes_at(
        self,
        parameter_index: UInt64,
        moment_kind: OptimizerMomentKind,
    ) raises OptimizerStateError -> List[UInt8]:
        if parameter_index >= self.parameter_state_count():
            raise OptimizerStateError.index_out_of_range
        return self._parameter_states[Int(parameter_index)].moment_q8_codes(
            moment_kind
        )

    def moment_q8_scale_bits_at(
        self,
        parameter_index: UInt64,
        moment_kind: OptimizerMomentKind,
    ) raises OptimizerStateError -> List[UInt32]:
        if parameter_index >= self.parameter_state_count():
            raise OptimizerStateError.index_out_of_range
        return self._parameter_states[
            Int(parameter_index)
        ].moment_q8_scale_bits(moment_kind)

    def cohort_count(self) -> UInt64:
        return self._cohort_ages.cohort_count()

    def cohort_product_bits_at(
        self, moment_kind: OptimizerMomentKind, cohort_ordinal: UInt64
    ) raises OptimizerStateError -> UInt32:
        return self._cohort_ages.product_bits_at(moment_kind, cohort_ordinal)

    def update_count(self) -> UInt64:
        return self._cohort_ages.update_count()
