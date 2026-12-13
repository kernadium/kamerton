"""Uniform OPT-STATE inventory fields and allocation plans; constructors remain native."""

import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Literal, Protocol, cast

from kamerton_python_shared.configuration.metadata import (
    OptimizerModelDimensions,
    ParameterDescriptor,
    ParameterShape,
)
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode
from kamerton_python_shared.optimizer.state.persisted_values import (
    cohort_product_count,
    require_state_extent,
    state_tensor_specs,
)
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant

type MomentStorageKind = Literal["binary32", "blockwise_q8"]
type MomentRole = Literal["first_moment", "second_moment"]

# Contract: OPT-STATE-001 fixes 256-element tensor-local blocks and the raw zero words.
_Q8_BLOCK_SIZE = 256
_Q8_MATRIX_ELEMENT_THRESHOLD = 4096  # Contract: OPT-STATE-001 matrix-only Q8 eligibility.
_BINARY32_POSITIVE_ZERO_BITS = 0x0000_0000
_SIGNED_Q8_ZERO_CODE = 127
_UNSIGNED_Q8_ZERO_CODE = 0
_BINARY32_ONE_BITS = 0x3F80_0000  # Contract: OPT-AGE-001 fresh cohort products start at exact +1.


def eligible_blockwise_q8(enabled: bool, descriptor: ParameterDescriptor) -> bool:
    """Keep native variant selection and the original lazy matrix/extent admission."""

    return (
        enabled
        and descriptor.kind == "matrix_weight"
        and descriptor.shape.checked_element_count >= _Q8_MATRIX_ELEMENT_THRESHOLD
    )


class _ByteSizedElement(Protocol):
    @property
    def byte_count(self) -> int: ...


class _InitialPatternSpec(Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def shape(self) -> ParameterShape: ...

    @property
    def element_dtype(self) -> _ByteSizedElement: ...

    @property
    def fill_storage_bits(self) -> int: ...


class _PayloadRecord(Protocol):
    @property
    def payload(self) -> bytes: ...


def require_initial_storage_patterns(
    records: Mapping[str, _PayloadRecord],
    specs: Iterable[_InitialPatternSpec],
    refusal: Callable[[str], Exception],
) -> None:
    """Compare exact retained bytes after native callers admit count, variant and inventory."""

    for specification in specs:
        pattern = specification.fill_storage_bits.to_bytes(
            specification.element_dtype.byte_count, "little"
        )
        if (
            records[specification.canonical_name].payload
            != pattern * specification.shape.checked_element_count
        ):
            raise refusal("initial optimizer state differs from its exact native initial patterns")


@dataclass(frozen=True, slots=True)
class StateTensorSpecFields[Shape: ParameterShape, DataType: _ByteSizedElement]:
    canonical_name: str
    shape: Shape
    element_dtype: DataType
    fill_storage_bits: int

    @property
    def byte_extent(self) -> int:
        return self.shape.checked_element_count * self.element_dtype.byte_count


@dataclass(frozen=True, slots=True)
class MomentInventoryFields[TensorSpec]:
    storage_kind: MomentStorageKind
    tensors: tuple[TensorSpec, ...]

    def materialized_state[Tensor, Binary32Moment, BlockwiseMoment](
        self,
        tensors: Mapping[str, Tensor],
        constructors: tuple[
            Callable[[Tensor], Binary32Moment], Callable[[Tensor, Tensor], BlockwiseMoment]
        ],
    ) -> Binary32Moment | BlockwiseMoment:
        """Join actual materialized tensors through unchanged native moment constructors."""

        specs = cast(tuple[_StateSpecExtent, ...], self.tensors)
        if self.storage_kind == "binary32":
            return constructors[0](tensors[specs[0].canonical_name])
        return constructors[1](tensors[specs[0].canonical_name], tensors[specs[1].canonical_name])


@dataclass(frozen=True, slots=True)
class ParameterMomentInventoryFields[Descriptor, Moment]:
    descriptor: Descriptor
    first_moment: Moment
    second_moment: Moment


@dataclass(frozen=True, slots=True)
class OptimizerStateInventoryFields[ParameterMoment, TensorSpec]:
    parameter_moments: tuple[ParameterMoment, ...]
    first_beta_product: TensorSpec
    second_beta_product: TensorSpec

    def tensor_specs(self) -> tuple[TensorSpec, ...]:
        """Flatten the existing data-only inventory, without native allocation/admission."""

        parameters = cast(
            tuple[ParameterMomentInventoryFields[object, MomentInventoryFields[TensorSpec]], ...],
            self.parameter_moments,
        )
        return state_tensor_specs(parameters, self.first_beta_product, self.second_beta_product)


type _Spec[Shape: ParameterShape, DataType: _ByteSizedElement] = StateTensorSpecFields[
    Shape, DataType
]
type _Moment[Shape: ParameterShape, DataType: _ByteSizedElement] = MomentInventoryFields[
    _Spec[Shape, DataType]
]
type _ParamMoment[Descriptor, Shape: ParameterShape, DataType: _ByteSizedElement] = (
    ParameterMomentInventoryFields[Descriptor, _Moment[Shape, DataType]]
)
type _Inventory[Descriptor, Shape: ParameterShape, DataType: _ByteSizedElement] = (
    OptimizerStateInventoryFields[_ParamMoment[Descriptor, Shape, DataType], _Spec[Shape, DataType]]
)


@dataclass(frozen=True, slots=True)
class CohortProductInventoryFactory[Shape: ParameterShape, DataType: _ByteSizedElement]:
    """Construct the two original +1 product allocations through native value constructors."""

    binary32: DataType

    def for_model(
        self,
        model: OptimizerModelDimensions,
        shape: Callable[[tuple[int, ...]], Shape],
        maximum_count: int,
        refusal: Callable[[str], Exception],
    ) -> tuple[_Spec[Shape, DataType], _Spec[Shape, DataType]]:
        try:
            count = cohort_product_count(model, maximum_count)
        except ValueError as error:
            raise refusal(str(error)) from error
        return self.build(shape((count,)))

    def build(self, shape: Shape) -> tuple[_Spec[Shape, DataType], _Spec[Shape, DataType]]:
        return (
            StateTensorSpecFields(
                "optimizer_state.first_beta_product", shape, self.binary32, _BINARY32_ONE_BITS
            ),
            StateTensorSpecFields(
                "optimizer_state.second_beta_product", shape, self.binary32, _BINARY32_ONE_BITS
            ),
        )


@dataclass(frozen=True, slots=True)
class StateInventoryFactory[
    Model,
    Descriptor,
    Shape: ParameterShape,
    DataType: _ByteSizedElement,
]:
    """Compose the original ordered inventory through engine-owned metadata constructors."""

    moment: Callable[[Descriptor, MomentRole, OptimizerVariant], _Moment[Shape, DataType]]
    parameter: Callable[
        [Descriptor, _Moment[Shape, DataType], _Moment[Shape, DataType]],
        _ParamMoment[Descriptor, Shape, DataType],
    ]
    cohort_products: Callable[[Model], tuple[_Spec[Shape, DataType], _Spec[Shape, DataType]]]
    extent_refusal: Callable[[str], Exception]

    @classmethod
    def for_metadata(
        cls,
        types: tuple[type[Model], type[Descriptor], Callable[[tuple[int, ...]], Shape]],
        dtypes: tuple[DataType, DataType],
        error_type: Callable[[OptimizerStateErrorCode, str], Exception],
    ) -> StateInventoryFactory[Model, Descriptor, Shape, DataType]:
        """Bind native metadata and derive its FP32 word limit once from the host byte limit."""

        _model_type, _descriptor_type, construct_shape = types
        binary32, uint8 = dtypes
        refusal = partial(error_type, OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE)
        maximum_count = sys.maxsize // binary32.byte_count
        moment_factory = MomentInventoryFactory(construct_shape, binary32, uint8)
        product_factory = CohortProductInventoryFactory[Shape, DataType](binary32)
        return cls(
            lambda descriptor, role, variant: moment_factory.for_descriptor(
                cast(ParameterDescriptor, descriptor),
                role,
                eligible_blockwise_q8(
                    variant.uses_blockwise_q8(), cast(ParameterDescriptor, descriptor)
                ),
            ),
            ParameterMomentInventoryFields,
            lambda model: product_factory.for_model(
                cast(OptimizerModelDimensions, model), construct_shape, maximum_count, refusal
            ),
            refusal,
        )

    def build(
        self, model: Model, plan: Iterable[Descriptor], variant: OptimizerVariant
    ) -> _Inventory[Descriptor, Shape, DataType]:
        parameters = tuple(
            self.parameter(
                descriptor,
                self.moment(descriptor, "first_moment", variant),
                self.moment(descriptor, "second_moment", variant),
            )
            for descriptor in plan
        )
        return OptimizerStateInventoryFields(parameters, *self.cohort_products(model))

    def build_checked(
        self, scope: tuple[Model, Iterable[Descriptor], OptimizerVariant]
    ) -> _Inventory[Descriptor, Shape, DataType]:
        try:
            inventory = self.build(*scope)
            try:
                require_state_extent(
                    ((spec.canonical_name, spec.byte_extent) for spec in inventory.tensor_specs()),
                    sys.maxsize,
                )
            except ValueError as error:
                raise self.extent_refusal(str(error)) from error
            return inventory
        except MemoryError as error:
            raise self.extent_refusal(
                "optimizer-state inventory allocation failed during preflight"
            ) from error


class _StateSpecExtent(Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def byte_extent(self) -> int: ...


@dataclass(frozen=True, slots=True)
class MomentInventoryFactory[Shape: ParameterShape, DataType: _ByteSizedElement]:
    """Invoke native value constructors for the existing uniform moment allocation plan."""

    tensor_shape: Callable[[tuple[int, ...]], Shape]
    binary32: DataType
    uint8: DataType

    def for_descriptor(
        self,
        descriptor: ParameterDescriptor,
        role: MomentRole,
        blockwise_q8: bool,
    ) -> _Moment[Shape, DataType]:
        # The native plan has already supplied this factory's exact shape type.
        return self.build(
            descriptor.name.canonical_name, cast(Shape, descriptor.shape), role, blockwise_q8
        )

    def build(
        self, parameter_name: str, shape: Shape, role: MomentRole, blockwise_q8: bool
    ) -> _Moment[Shape, DataType]:
        prefix = f"{parameter_name}.{role}"
        if not blockwise_q8:
            return MomentInventoryFields(
                "binary32",
                (
                    StateTensorSpecFields(
                        prefix, shape, self.binary32, _BINARY32_POSITIVE_ZERO_BITS
                    ),
                ),
            )
        code_bits = _SIGNED_Q8_ZERO_CODE if role == "first_moment" else _UNSIGNED_Q8_ZERO_CODE
        scale_count = (shape.checked_element_count + _Q8_BLOCK_SIZE - 1) // _Q8_BLOCK_SIZE
        return MomentInventoryFields(
            "blockwise_q8",
            (
                StateTensorSpecFields(f"{prefix}.moment_code", shape, self.uint8, code_bits),
                StateTensorSpecFields(
                    f"{prefix}.moment_scale",
                    self.tensor_shape((scale_count,)),
                    self.binary32,
                    _BINARY32_POSITIVE_ZERO_BITS,
                ),
            ),
        )


class _OptimizerVariant[Variant](Protocol):
    @property
    def optimizer_variant(self) -> Variant: ...


class _InventoryConfiguration[Model, Variant](Protocol):
    @property
    def model_configuration(self) -> Model: ...

    @property
    def optimizer_configuration(self) -> _OptimizerVariant[Variant] | None: ...


class _StateInventory[Spec](Protocol):
    def tensor_specs(self) -> tuple[Spec, ...]: ...


def configuration_inventory_specs[Model, Variant, Plan, Spec](
    configuration: _InventoryConfiguration[Model, Variant],
    read_plan: Callable[[Model], Plan],
    build_inventory: Callable[[Model, Plan, Variant], _StateInventory[Spec]],
) -> tuple[Spec, ...]:
    """Read the native admitted variant and plan only after the caller's freshness guard."""

    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    return build_inventory(
        configuration.model_configuration,
        read_plan(configuration.model_configuration),
        optimizer.optimizer_variant,
    ).tensor_specs()
