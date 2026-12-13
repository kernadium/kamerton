"""Original backend-free optimizer-program scalar admission, shared once per family."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, cast, get_args, get_origin

from kamerton_python_shared.configuration.metadata import (
    ModelDimensions,
    OptimizerScalars,
    ParameterDescriptor,
)
from kamerton_python_shared.optimizer.state.custody import CohortActivity
from kamerton_python_shared.optimizer.state.persisted_values import is_exact_binary32


class CohortActivityAdmission(Protocol):
    """A static native binding, not a method that consumes an implicit request instance."""

    def __call__(self, activity: CohortActivity, count: int, /) -> None: ...


_MAXIMUM_UNSIGNED_64 = (1 << 64) - 1  # Contract: OPT-STATE-001 address representation.
_OUTPUT_SPEC_TYPE_ARGUMENTS = 2  # (Shape, DataType) generic arguments and (FP32, UINT8) dtypes.


@dataclass(frozen=True, slots=True)
class StorageRequestBoundary[View, Shape, DataType]:
    """Validate metadata using each native port's exact admitted classes and refusal."""

    view_type: type[View]
    shape_type: type[Shape]
    admitted_dtype: Callable[[DataType], bool]
    refusal: Callable[[str], Exception]

    def require(
        self,
        view: View,
        shape: Shape,
        dtype: DataType,
        messages: tuple[str, str, str],
    ) -> None:
        if type(view) is not self.view_type:
            raise self.refusal(messages[0])
        if type(shape) is not self.shape_type:
            raise self.refusal(messages[1])
        if not self.admitted_dtype(dtype):
            raise self.refusal(messages[2])


@dataclass(frozen=True, slots=True, kw_only=True)
class ProgramOutputSpecFields[Shape, DataType]:
    role: str
    shape: Shape
    element_dtype: DataType

    def _require_metadata(
        self,
        shape_type: type[Shape],
        dtypes: tuple[DataType, ...],
        refusal: Callable[[str], Exception],
    ) -> None:
        if type(self.role) is not str or not self.role:
            raise refusal("optimizer program output role must be nonempty")
        if type(self.shape) is not shape_type:
            raise refusal("optimizer program output shape must be exact")
        if self.element_dtype not in dtypes:
            raise refusal("optimizer program output dtype is unsupported")


def _bound_output_spec_types(cls: type[object]) -> tuple[type[object], type[object]] | None:
    for base in getattr(cls, "__orig_bases__", ()):
        if get_origin(base) is not ValidatedProgramOutputSpecFields:
            continue
        arguments = get_args(base)
        if (
            len(arguments) == _OUTPUT_SPEC_TYPE_ARGUMENTS
            and isinstance(arguments[0], type)
            and isinstance(arguments[1], type)
        ):
            return arguments[0], arguments[1]
    return None


@dataclass(frozen=True, slots=True, kw_only=True)
class ValidatedProgramOutputSpecFields[Shape, DataType](ProgramOutputSpecFields[Shape, DataType]):
    """Use the optimizer port's bound native metadata admission, not reset-spec admission."""

    _output_shape_type: ClassVar[type[object]]
    _output_dtypes: ClassVar[tuple[object, ...]]
    _output_error: ClassVar[type[Exception]]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if getattr(cls, "__parameters__", ()):
            return
        bound = _bound_output_spec_types(cls)
        if bound is None:
            raise TypeError("validated program output spec must bind concrete shape and dtype")
        shape_type, dtype_type = bound
        dtypes = getattr(cls, "_output_dtypes", None)
        error = getattr(cls, "_output_error", None)
        if (
            not isinstance(dtypes, tuple)
            or len(dtypes) != _OUTPUT_SPEC_TYPE_ARGUMENTS
            or any(type(dtype) is not dtype_type for dtype in dtypes)
        ):
            raise TypeError("validated program output spec must declare two admitted dtypes")
        if not (isinstance(error, type) and issubclass(error, Exception)):
            raise TypeError("validated program output spec must declare an exception class")
        cls._output_shape_type = shape_type

    def __post_init__(self) -> None:
        self._require_metadata(
            cast(type[Shape], self._output_shape_type),
            cast(tuple[DataType, ...], self._output_dtypes),
            self._output_error,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterUpdateScalarValues:
    element_count: int
    cohort_base: int
    cohort_divisor: int
    cohort_modulus: int
    cohort_by_modulus: bool
    apply_weight_decay: bool
    learning_rate: float
    beta_one: float
    beta_two: float
    optimizer_epsilon: float
    weight_decay: float

    _scalar_error: ClassVar[type[Exception]]

    def __post_init__(self) -> None:
        require_parameter_update_scalars(self, self._scalar_error)


def parameter_update_scalars[Scalars: ParameterUpdateScalarValues](
    scalar_type: type[Scalars],
    element_count: int,
    cohort_address: tuple[int, int, int, bool],
    apply_weight_decay: bool,
    optimizer: OptimizerScalars,
) -> Scalars:
    """Construct original scalar metadata through the caller's unchanged native value class."""

    base, divisor, modulus, by_modulus = cohort_address
    return scalar_type(
        element_count=element_count,
        cohort_base=base,
        cohort_divisor=divisor,
        cohort_modulus=modulus,
        cohort_by_modulus=by_modulus,
        apply_weight_decay=apply_weight_decay,
        learning_rate=optimizer.learning_rate,
        beta_one=optimizer.beta_one,
        beta_two=optimizer.beta_two,
        optimizer_epsilon=optimizer.optimizer_epsilon,
        weight_decay=optimizer.weight_decay,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerPortBoundary[View, Spec: ValidatedProgramOutputSpecFields[Any, Any]]:
    """Native view and output-spec bindings shared by one engine's step and reset ports."""

    view_type: type[View]
    output_spec: type[Spec]

    @property
    def shape_type(self) -> type[object]:
        return self.output_spec._output_shape_type

    @property
    def error(self) -> type[Exception]:
        return self.output_spec._output_error

    @property
    def dtypes(self) -> tuple[object, object]:
        return cast(tuple[object, object], self.output_spec._output_dtypes)

    @property
    def construct_output(self) -> _OutputSpecConstructor[object, object, Spec]:
        return cast(_OutputSpecConstructor[object, object, Spec], self.output_spec)


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerProgramBoundary[
    View,
    Scalars: ParameterUpdateScalarValues,
    Identity,
    Spec: ValidatedProgramOutputSpecFields[Any, Any],
](OptimizerPortBoundary[View, Spec]):
    """Native metadata and explicit step program identities for one engine's update ports."""

    scalar_type: type[Scalars]
    authenticate_activity: CohortActivityAdmission
    advance_identity: Identity
    adamw32_identity: Identity
    hybrid_identity: Identity


@dataclass(frozen=True, slots=True, kw_only=True)
class AdvanceCohortRequestFields[View, Identity = object, Spec = object]:
    first_beta_product: View
    second_beta_product: View
    beta_one: float
    beta_two: float
    cohort_activity: CohortActivity

    _program_boundary: ClassVar[OptimizerProgramBoundary[Any, Any, Any, Any]]
    _non_finite_beta: ClassVar[str]
    _out_of_domain_beta: ClassVar[str]

    def _boundary(
        self,
    ) -> OptimizerProgramBoundary[
        View, ParameterUpdateScalarValues, Identity, ValidatedProgramOutputSpecFields[Any, Any]
    ]:
        return cast(
            OptimizerProgramBoundary[
                View,
                ParameterUpdateScalarValues,
                Identity,
                ValidatedProgramOutputSpecFields[Any, Any],
            ],
            self._program_boundary,
        )

    @property
    def program_identity(self) -> Identity:
        return self._boundary().advance_identity

    @property
    def output_specs(self) -> tuple[Spec, ...]:
        boundary = self._boundary()
        view = cast(_ProductView, self.first_beta_product)
        construct_shape = cast(Callable[[tuple[int, ...]], object], boundary.shape_type)
        shape = construct_shape(view.descriptor.shape_dimensions)
        return cast(
            tuple[Spec, ...],
            uniform_program_output_specs(
                ("first_beta_product", "second_beta_product"),
                shape,
                boundary.dtypes[0],
                boundary.construct_output,
            ),
        )

    def __post_init__(self) -> None:
        boundary = self._boundary()
        if any(type(view) is not boundary.view_type for view in self.input_views):
            raise boundary.error("cohort products must be exact TensorViews")
        view = cast(_ProductView, self.first_beta_product)
        boundary.authenticate_activity(
            self.cohort_activity, view.descriptor.storage_extent_elements
        )
        values = self.beta_one, self.beta_two
        if any(type(value) is not float or not math.isfinite(value) for value in values):
            raise boundary.error(self._non_finite_beta)
        if (
            any(not is_exact_binary32(value) for value in values)
            or not 0.0 <= self.beta_one < 1.0
            or not 0.0 <= self.beta_two < 1.0
        ):
            raise boundary.error(self._out_of_domain_beta)

    @property
    def input_views(self) -> tuple[View, ...]:
        return self.first_beta_product, self.second_beta_product


def uniform_program_output_specs[Shape, DataType, Spec](
    roles: tuple[str, ...],
    shape: Shape,
    dtype: DataType,
    create_spec: _OutputSpecConstructor[Shape, DataType, Spec],
) -> tuple[Spec, ...]:
    """Project fixed output roles through each engine's native specification constructor."""

    return tuple(create_spec(role=role, shape=shape, element_dtype=dtype) for role in roles)


class _OutputSpecConstructor[Shape, DataType, Spec](Protocol):
    def __call__(self, *, role: str, shape: Shape, element_dtype: DataType) -> Spec: ...


def hybrid_parameter_output_specs[Shape, DataType, Spec](
    shape: Shape,
    scale_shape: Shape,
    dtypes: tuple[DataType, DataType],
    create_spec: _OutputSpecConstructor[Shape, DataType, Spec],
) -> tuple[Spec, ...]:
    """Retain original output order and native constructor calls without executing an update."""

    binary32, uint8 = dtypes
    return (
        create_spec(role="parameter", shape=shape, element_dtype=binary32),
        create_spec(role="first_moment_code", shape=shape, element_dtype=uint8),
        create_spec(role="first_moment_scale", shape=scale_shape, element_dtype=binary32),
        create_spec(role="second_moment_code", shape=shape, element_dtype=uint8),
        create_spec(role="second_moment_scale", shape=scale_shape, element_dtype=binary32),
    )


class ParameterUpdateScalarFields(Protocol):
    @property
    def element_count(self) -> int: ...

    @property
    def cohort_base(self) -> int: ...

    @property
    def cohort_divisor(self) -> int: ...

    @property
    def cohort_modulus(self) -> int: ...

    @property
    def cohort_by_modulus(self) -> bool: ...

    @property
    def apply_weight_decay(self) -> bool: ...

    @property
    def learning_rate(self) -> float: ...

    @property
    def beta_one(self) -> float: ...

    @property
    def beta_two(self) -> float: ...

    @property
    def optimizer_epsilon(self) -> float: ...

    @property
    def weight_decay(self) -> float: ...


class GraphParameterRole(Protocol):
    @property
    def graph_role(self) -> str: ...

    @property
    def block_ordinal(self) -> int | None: ...


def parameter_cohort_address(
    model: ModelDimensions, parameter: GraphParameterRole, refusal: Callable[[str], Exception]
) -> tuple[int, int, int, bool]:
    """The existing OPT-AGE-001 ordinal mapping, without calculating an optimizer update."""

    model_width = model.model_width
    intermediate_width = model.intermediate_width
    block_width = model_width + intermediate_width
    blocks_end = model_width + model.block_count * block_width
    output_base = model_width + blocks_end
    role = parameter.graph_role
    block_number = parameter.block_ordinal or 0
    if role == "input_projection_weight":
        return 0, model.input_width, 1, False
    if role == "block_normalization_scale":
        return model_width + block_number * block_width, 1, 1, False
    if role in ("block_up_projection_weight", "block_gate_projection_weight"):
        return model_width + block_number * block_width + model_width, model_width, 1, False
    if role == "block_down_projection_weight":
        return model_width + block_number * block_width + model_width, 1, intermediate_width, True
    if role == "final_normalization_scale":
        return blocks_end, 1, 1, False
    if role in ("output_projection_weight", "output_projection_bias"):
        return output_base, model_width if role == "output_projection_weight" else 1, 1, False
    raise refusal("optimizer parameter role is outside GRAPH-001")


def descriptor_update_scalars[Scalars: ParameterUpdateScalarValues](
    model: ModelDimensions,
    descriptor: ParameterDescriptor,
    optimizer: OptimizerScalars,
    scalar_type: type[Scalars],
    refusal: Callable[[str], Exception],
) -> Scalars:
    """Join unchanged cohort addressing and native scalar construction for one descriptor."""

    address = parameter_cohort_address(model, descriptor, refusal)
    return parameter_update_scalars(
        scalar_type,
        descriptor.shape.checked_element_count,
        address,
        descriptor.graph_role != "output_projection_bias",
        optimizer,
    )


def require_storage_byte_extent(
    element_count: int,
    byte_count: int,
    byte_extent: object,
    operation: str,
    error_type: Callable[[str], Exception],
) -> None:
    """Check the original unsigned-64 transfer extent after native type admission."""

    expected_extent = element_count * byte_count
    if (
        type(byte_extent) is not int
        or not 1 <= byte_extent <= _MAXIMUM_UNSIGNED_64
        or byte_extent != expected_extent
    ):
        raise error_type(f"{operation} byte extent differs from its shape")


def require_uniform_storage_bits(
    byte_count: int, fill_storage_bits: object, error_type: Callable[[str], Exception]
) -> None:
    """Retain exact integer admission and the original same-width raw-bit bound."""

    maximum_bits = (1 << (8 * byte_count)) - 1
    if type(fill_storage_bits) is not int or not 0 <= fill_storage_bits <= maximum_bits:
        raise error_type("uniform-view fill bits exceed their storage width")


def require_parameter_update_scalars(
    values: ParameterUpdateScalarFields, error_type: Callable[[str], Exception]
) -> None:
    """Retain original predicate order, binary32 law and exact native refusal text."""
    integer_values = (
        values.element_count,
        values.cohort_base,
        values.cohort_divisor,
        values.cohort_modulus,
    )
    if (
        any(type(value) is not int for value in integer_values)
        or not 1 <= values.element_count <= _MAXIMUM_UNSIGNED_64
        or not 0 <= values.cohort_base <= _MAXIMUM_UNSIGNED_64
        or not 1 <= values.cohort_divisor <= _MAXIMUM_UNSIGNED_64
        or not 1 <= values.cohort_modulus <= _MAXIMUM_UNSIGNED_64
    ):
        raise error_type("optimizer program scalar extents are invalid")
    if type(values.cohort_by_modulus) is not bool or type(values.apply_weight_decay) is not bool:
        raise error_type("optimizer program predicates must be booleans")
    numeric_values = (
        values.learning_rate,
        values.beta_one,
        values.beta_two,
        values.optimizer_epsilon,
        values.weight_decay,
    )
    if any(type(value) is not float or not math.isfinite(value) for value in numeric_values):
        raise error_type("optimizer program values must be finite floats")
    if any(not is_exact_binary32(value) for value in numeric_values):
        raise error_type("optimizer program values must be exact binary32")
    if (
        values.learning_rate <= 0.0
        or not 0.0 <= values.beta_one < 1.0
        or not 0.0 <= values.beta_two < 1.0
        or values.optimizer_epsilon <= 0.0
        or values.weight_decay < 0.0
        or values.learning_rate * values.weight_decay >= 1.0
    ):
        raise error_type("optimizer program values are outside OPT-STATE-001")


class _ProductDescriptor(Protocol):
    @property
    def shape_dimensions(self) -> tuple[int, ...]: ...

    @property
    def storage_extent_elements(self) -> int: ...


class _ProductView(Protocol):
    @property
    def descriptor(self) -> _ProductDescriptor: ...
