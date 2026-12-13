"""Static native-program metadata and extent checks; execution and view custody stay native."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_python_shared.configuration.metadata import ParameterShape
from kamerton_python_shared.data_type.storage import TensorViewClass, parameter_storage_matches
from kamerton_python_shared.optimizer.program.metadata import (
    AdvanceCohortRequestFields,
    ParameterUpdateScalarValues,
)
from kamerton_python_shared.optimizer.program.parameter_requests import (
    AdamWParameterRequestFields,
    HybridParameterRequestFields,
)
from kamerton_python_shared.optimizer.reset.metadata import ResetParameterFields
from kamerton_python_shared.optimizer.state.custody import CohortActivity, StateStorageDescriptor

# Every optimizer program input is a contiguous zero-offset row-major view.
_VIEW_CLASS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR


class _CustodiedView(Protocol):
    @property
    def descriptor(self) -> StateStorageDescriptor[object]: ...


@dataclass(frozen=True, slots=True)
class OptimizerInputCustody[View: _CustodiedView, Shape: ParameterShape, DataType]:
    """One input signature/alias loop with engine-owned device predicates and errors."""

    read_descriptor: Callable[[View], StateStorageDescriptor[object]]
    reauthenticate: Callable[[View], None]
    native_device_matches: Callable[[View, View], bool]
    refusal: Callable[[str], Exception]

    def authenticate(
        self, expected: tuple[tuple[View, Shape, DataType], ...], message: str
    ) -> View:
        anchor = expected[0][0]
        identities: set[object] = set()
        for view, shape, dtype in expected:
            self.reauthenticate(view)
            descriptor = self.read_descriptor(view)
            if (
                not parameter_storage_matches(descriptor, shape, dtype, _VIEW_CLASS)
                or not self.native_device_matches(anchor, view)
                or descriptor.storage_identity in identities
            ):
                raise self.refusal(message)
            identities.add(descriptor.storage_identity)
        return anchor


def require_cohort_activity(
    activity: CohortActivity,
    permitted_counts: tuple[int, ...],
    *,
    refusal: Callable[[str], Exception],
    message: str,
) -> None:
    """Validate the exact activity type and the native signature's explicitly permitted lengths.

    Its bits were checked when it was built and cannot change.
    """
    if type(activity) is not CohortActivity or len(activity) not in permitted_counts:
        raise refusal(message)


class CohortModelDimensions(Protocol):
    """The admitted model widths that fix the OPT-AGE-001 update-cohort count."""

    @property
    def model_width(self) -> int: ...

    @property
    def intermediate_width(self) -> int: ...

    @property
    def block_count(self) -> int: ...

    @property
    def output_width(self) -> int: ...


def decode_frozen_cohort_ordinals(
    ordinal_texts: object, model: CohortModelDimensions
) -> frozenset[int]:
    """Decode a request's canonical, sorted, unique decimal cohort ordinals for the family.

    The engines' own decoder: the reference keeps an independent one, and a parity test
    compares both on one corpus. Every refusal is a ValueError.
    """

    # OPT-AGE-001: cohorts = 2 * model_width + block_count * (model_width + intermediate_width)
    # + output_width.
    count = (
        2 * model.model_width
        + model.block_count * (model.model_width + model.intermediate_width)
        + model.output_width
    )
    if type(ordinal_texts) is not tuple:
        raise ValueError("freeze selection must use its exact shared representation")
    values: list[int] = []
    for text in ordinal_texts:
        if (
            type(text) is not str
            or not text.isascii()
            or not text.isdecimal()
            or (text != "0" and text.startswith("0"))
            or len(text) > len(str(count - 1))
        ):
            raise ValueError("freeze ordinal must be canonical target-bound decimal")
        value = int(text)
        if value >= count or (values and value <= values[-1]):
            raise ValueError("freeze ordinals must be sorted unique complete target cohorts")
        values.append(value)
    return frozenset(values)


class _ViewShape(Protocol):
    @property
    def shape_dimensions(self) -> tuple[int, ...]: ...


class _ShapedView(Protocol):
    @property
    def descriptor(self) -> _ViewShape: ...


def authenticate_program_input_signature[Inputs, Anchor](
    read_inputs: Callable[[], Inputs],
    authenticate: Callable[[Inputs, str], Anchor],
    activity: Callable[[], None],
    parameter_extents: Callable[[], None],
) -> Anchor:
    """One native-input dispatch sequence; activity and extent policies remain explicit."""

    activity()
    anchor = authenticate(
        read_inputs(), "optimizer program input differs from its authenticated signature"
    )
    parameter_extents()
    return anchor


def require_optimizer_parameter_extents[
    View: _ExtentView,
    Shape: ParameterShape,
    Scalars: ParameterUpdateScalarValues,
    Identity,
    Spec,
](
    request: (
        AdvanceCohortRequestFields[View, Identity, Spec]
        | AdamWParameterRequestFields[View, Shape, Scalars, Identity, Spec]
        | HybridParameterRequestFields[View, Shape, Scalars, Identity, Spec]
    ),
    native_limits: tuple[int, int],
    refusal: Callable[[str], Exception],
) -> None:
    """Check actual parameter/product/scale extents against native offset limits.

    A modulus wraps: its maximum selected offset is not necessarily the last offset.
    The native adapter supplies its actual index limit and retained Q8 block size.
    """

    if isinstance(request, AdvanceCohortRequestFields):
        return
    if not isinstance(request, (AdamWParameterRequestFields, HybridParameterRequestFields)):
        raise refusal("optimizer program request is outside its closed extent signature")
    scalars = request.scalars
    parameter_count = request.shape.checked_element_count
    first_product_count = request.first_beta_product.descriptor.storage_extent_elements
    second_product_count = request.second_beta_product.descriptor.storage_extent_elements
    maximum_elements, block_size = native_limits
    if (
        isinstance(request, HybridParameterRequestFields)
        and request.scale_shape.checked_element_count
        != (scalars.element_count + block_size - 1) // block_size
    ):
        raise refusal("optimizer program extents differ from their parameter/cohort signature")
    maximum_offset = (
        min(scalars.element_count, scalars.cohort_modulus) - 1
        if scalars.cohort_by_modulus
        else (scalars.element_count - 1) // scalars.cohort_divisor
    )
    if (
        scalars.element_count > maximum_elements
        or scalars.element_count != parameter_count
        or second_product_count != first_product_count
        or scalars.cohort_base + maximum_offset >= first_product_count
    ):
        raise refusal("optimizer program extents differ from their parameter/cohort signature")


class _ExtentDescriptor(Protocol):
    @property
    def storage_extent_elements(self) -> int: ...


class _ExtentView(Protocol):
    @property
    def descriptor(self) -> _ExtentDescriptor: ...


def reset_parameter_shape[Shape: ParameterShape](
    shape: Shape, is_row: bool, construct_shape: Callable[[tuple[int, ...]], Shape]
) -> Shape:
    """Project the existing row/column reset extent through the native shape constructor."""

    return construct_shape((shape.dimensions[1] if is_row else shape.dimensions[0],))


def reset_program_inputs[View, Shape: ParameterShape, DataType](
    request: object,
    kinds: tuple[type[object], type[object], type[object]],
    metadata: tuple[Callable[[tuple[int, ...]], Shape], DataType, DataType],
    q8_operands: Callable[[], tuple[tuple[View, Shape, DataType], ...]],
) -> tuple[tuple[View, Shape, DataType], ...]:
    """Project the closed reset signature; native code supplies extra actual Q8 operands."""

    parameter_kind, binary32_kind, q8_kind = kinds
    shape_type, binary32, uint8 = metadata
    if type(request) is parameter_kind:
        parameter = cast(ResetParameterFields[View, Shape], request)
        reset_shape = reset_parameter_shape(parameter.shape, parameter.axis == 0, shape_type)
        return reset_parameter_inputs(parameter, reset_shape, binary32)
    if type(request) is binary32_kind:
        return reset_moment_inputs(cast(_MomentInputs[View, Shape], request), binary32)
    if type(request) is q8_kind:
        return (
            *reset_blockwise_inputs(
                cast(_BlockwiseInputs[View, Shape], request), (binary32, uint8)
            ),
            *q8_operands(),
        )
    products = cast(_ResetProductInputs[View, Shape], request)
    return product_inputs(products, products.shape, binary32)


def optimizer_program_inputs[View: _ShapedView, Shape, Scalars, DataType](
    request: AdvanceCohortRequestFields[View]
    | AdamWParameterRequestFields[View, Shape, Scalars]
    | HybridParameterRequestFields[View, Shape, Scalars],
    native_kinds: tuple[type[object], type[object]],
    construct_shape: Callable[[tuple[int, ...]], Shape],
    dtypes: tuple[DataType, DataType],
) -> tuple[tuple[View, Shape, DataType], ...]:
    """Dispatch only signature metadata; engines retain exact request admission/execution."""

    product_kind, adamw_kind = native_kinds
    binary32, uint8 = dtypes
    if type(request) is product_kind:
        products = cast(AdvanceCohortRequestFields[View], request)
        shape = construct_shape(products.first_beta_product.descriptor.shape_dimensions)
        return product_inputs(products, shape, binary32)
    parameter = cast(
        AdamWParameterRequestFields[View, Shape, Scalars]
        | HybridParameterRequestFields[View, Shape, Scalars],
        request,
    )
    shape = parameter.shape
    product_shape = construct_shape(parameter.first_beta_product.descriptor.shape_dimensions)
    if type(request) is adamw_kind:
        return adamw_inputs(
            cast(AdamWParameterRequestFields[View, Shape, Scalars], parameter),
            product_shape,
            binary32,
        )
    return hybrid_inputs(
        cast(HybridParameterRequestFields[View, Shape, Scalars], parameter),
        (shape, product_shape),
        (binary32, uint8),
    )


class _ProductInputs[View](Protocol):
    @property
    def first_beta_product(self) -> View: ...

    @property
    def second_beta_product(self) -> View: ...


class _ResetProductInputs[View, Shape](_ProductInputs[View], Protocol):
    @property
    def shape(self) -> Shape: ...


class _MomentInputs[View, Shape](Protocol):
    @property
    def first_moment(self) -> View: ...

    @property
    def second_moment(self) -> View: ...

    @property
    def shape(self) -> Shape: ...


class _BlockwiseInputs[View, Shape](Protocol):
    @property
    def first_moment_code(self) -> View: ...

    @property
    def first_moment_scale(self) -> View: ...

    @property
    def second_moment_code(self) -> View: ...

    @property
    def second_moment_scale(self) -> View: ...

    @property
    def shape(self) -> Shape: ...

    @property
    def scale_shape(self) -> Shape: ...


class _HybridInputs[View, Shape](_BlockwiseInputs[View, Shape], _ProductInputs[View], Protocol):
    @property
    def parameter(self) -> View: ...

    @property
    def gradient(self) -> View: ...


def product_inputs[View, Shape, DataType](
    request: _ProductInputs[View], shape: Shape, binary32: DataType
) -> tuple[tuple[View, Shape, DataType], ...]:
    return (
        (request.first_beta_product, shape, binary32),
        (request.second_beta_product, shape, binary32),
    )


def adamw_inputs[View, Shape, Scalars, DataType](
    request: AdamWParameterRequestFields[View, Shape, Scalars],
    product_shape: Shape,
    binary32: DataType,
) -> tuple[tuple[View, Shape, DataType], ...]:
    shape = request.shape
    return (
        (request.parameter, shape, binary32),
        (request.gradient, shape, binary32),
        (request.first_moment, shape, binary32),
        (request.second_moment, shape, binary32),
        (request.first_beta_product, product_shape, binary32),
        (request.second_beta_product, product_shape, binary32),
    )


def hybrid_inputs[View, Shape, DataType](
    request: _HybridInputs[View, Shape],
    shapes: tuple[Shape, Shape],
    dtypes: tuple[DataType, DataType],
) -> tuple[tuple[View, Shape, DataType], ...]:
    shape, product_shape = shapes
    binary32, uint8 = dtypes
    return (
        (request.parameter, shape, binary32),
        (request.gradient, shape, binary32),
        (request.first_moment_code, shape, uint8),
        (request.first_moment_scale, request.scale_shape, binary32),
        (request.second_moment_code, shape, uint8),
        (request.second_moment_scale, request.scale_shape, binary32),
        (request.first_beta_product, product_shape, binary32),
        (request.second_beta_product, product_shape, binary32),
    )


def reset_parameter_inputs[View, Shape: ParameterShape, DataType](
    request: ResetParameterFields[View, Shape], reset_shape: Shape, binary32: DataType
) -> tuple[tuple[View, Shape, DataType], ...]:
    return (request.parameter, request.shape, binary32), (
        request.reset_values,
        reset_shape,
        binary32,
    )


def reset_moment_inputs[View, Shape, DataType](
    request: _MomentInputs[View, Shape], binary32: DataType
) -> tuple[tuple[View, Shape, DataType], ...]:
    return (
        (request.first_moment, request.shape, binary32),
        (request.second_moment, request.shape, binary32),
    )


def reset_blockwise_inputs[View, Shape, DataType](
    request: _BlockwiseInputs[View, Shape], dtypes: tuple[DataType, DataType]
) -> tuple[tuple[View, Shape, DataType], ...]:
    binary32, uint8 = dtypes
    return (
        (request.first_moment_code, request.shape, uint8),
        (request.first_moment_scale, request.scale_shape, binary32),
        (request.second_moment_code, request.shape, uint8),
        (request.second_moment_scale, request.scale_shape, binary32),
    )


@dataclass(frozen=True, slots=True)
class OptimizerProgramInputReader[View: _ShapedView, Shape, DataType]:
    """Bind native closed request kinds, shape constructor and stored operand dtypes."""

    request_types: tuple[type[object], type[object]]
    construct_shape: Callable[[tuple[int, ...]], Shape]
    stored_dtypes: tuple[DataType, DataType]

    def read(self, request: object) -> tuple[tuple[View, Shape, DataType], ...]:
        admitted = cast(
            AdvanceCohortRequestFields[View]
            | AdamWParameterRequestFields[View, Shape, object]
            | HybridParameterRequestFields[View, Shape, object],
            request,
        )
        return optimizer_program_inputs(
            admitted, self.request_types, self.construct_shape, self.stored_dtypes
        )
