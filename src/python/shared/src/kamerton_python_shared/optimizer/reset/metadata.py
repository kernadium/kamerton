"""Portable reset request fields, signatures and program identities; engines retain admission."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Final, Literal, Protocol, cast

from kamerton_python_shared.optimizer.program.metadata import OptimizerPortBoundary

_MATRIX_RANK = 2
_Q8_BLOCK_SIZE: Final = 256  # Contract: OPT-STATE-001 tensor-local moment block size.


class OptimizerResetProgramIdentity(StrEnum):
    """Closed reset programs; each engine's backend adapter resolves them to its own program."""

    RESET_PARAMETER_ROW = "reset_parameter_row"
    RESET_PARAMETER_COLUMN = "reset_parameter_column"
    RESET_BINARY32_MOMENTS_ROW = "reset_binary32_moments_row"
    RESET_BINARY32_MOMENTS_COLUMN = "reset_binary32_moments_column"
    RESET_BLOCKWISE_Q8_MOMENTS_ROW = "reset_blockwise_q8_moments_row"
    RESET_BLOCKWISE_Q8_MOMENTS_COLUMN = "reset_blockwise_q8_moments_column"
    RESET_COHORT_PRODUCTS = "reset_cohort_products"


def touched_q8_blocks(
    shape: tuple[int, ...], axis: Literal[0, 1], fixed_indices: tuple[int, ...]
) -> tuple[int, ...]:
    """Return the existing sorted touched-block set; native callers admit shapes and axes."""

    rows, columns = shape
    offsets = (
        (
            offset
            for fixed_index in fixed_indices
            for offset in range(fixed_index * columns, (fixed_index + 1) * columns)
        )
        if axis == 0
        else (row * columns + fixed_index for fixed_index in fixed_indices for row in range(rows))
    )
    return tuple(sorted({offset // _Q8_BLOCK_SIZE for offset in offsets}))


class _ResetShape(Protocol):
    @property
    def dimensions(self) -> tuple[int, ...]: ...

    @property
    def checked_element_count(self) -> int: ...


class _OutputSpecFactory[Shape, DataType, Spec](Protocol):
    def __call__(self, *, role: str, shape: Shape, element_dtype: DataType) -> Spec: ...


class _ResetMatrixFields[View, Shape: _ResetShape](Protocol):
    @property
    def shape(self) -> Shape: ...

    @property
    def axis(self) -> Literal[0, 1]: ...

    @property
    def fixed_index(self) -> int: ...

    @property
    def input_views(self) -> tuple[View, ...]: ...


class _ResetMatrixAdmission[View, Shape: _ResetShape, Spec]:
    """Shared admission, identity, and output specs for single-slice matrix reset requests."""

    __slots__ = ()
    _program_boundary: ClassVar[OptimizerPortBoundary[Any, Any]]
    _program_identities: ClassVar[
        tuple[OptimizerResetProgramIdentity, OptimizerResetProgramIdentity]
    ]
    _output_roles: ClassVar[tuple[str, ...]]

    @property
    def program_identity(self) -> OptimizerResetProgramIdentity:
        return self._program_identities[cast(_ResetMatrixFields[View, Shape], self).axis]

    @property
    def output_specs(self) -> tuple[Spec, ...]:
        boundary = self._program_boundary
        shape = cast(_ResetMatrixFields[View, Shape], self).shape
        binary32 = boundary.dtypes[0]
        return cast(
            tuple[Spec, ...],
            tuple(
                boundary.construct_output(role=role, shape=shape, element_dtype=binary32)
                for role in self._output_roles
            ),
        )

    def __post_init__(self) -> None:
        boundary = self._program_boundary
        fields = cast(_ResetMatrixFields[View, Shape], self)
        require_reset_views(
            fields.input_views, cast(type[View], boundary.view_type), boundary.error
        )
        axis = require_reset_axis(fields.axis, boundary.error)
        require_reset_rank_two(
            fields.shape,
            fields.fixed_index,
            axis,
            cast(type[Shape], boundary.shape_type),
            boundary.error,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetParameterFields[View, Shape: _ResetShape, Spec = object](
    _ResetMatrixAdmission[View, Shape, Spec]
):
    parameter: View
    reset_values: View
    shape: Shape
    axis: Literal[0, 1]
    fixed_index: int
    _program_identities = (
        OptimizerResetProgramIdentity.RESET_PARAMETER_ROW,
        OptimizerResetProgramIdentity.RESET_PARAMETER_COLUMN,
    )
    _output_roles = ("parameter",)

    @property
    def input_views(self) -> tuple[View, ...]:
        return self.parameter, self.reset_values


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetBinary32Fields[View, Shape: _ResetShape, Spec = object](
    _ResetMatrixAdmission[View, Shape, Spec]
):
    first_moment: View
    second_moment: View
    shape: Shape
    axis: Literal[0, 1]
    fixed_index: int
    _program_identities = (
        OptimizerResetProgramIdentity.RESET_BINARY32_MOMENTS_ROW,
        OptimizerResetProgramIdentity.RESET_BINARY32_MOMENTS_COLUMN,
    )
    _output_roles = ("first_moment", "second_moment")

    @property
    def input_views(self) -> tuple[View, ...]:
        return self.first_moment, self.second_moment


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetCohortFields[View, Shape: _ResetShape, Spec = object]:
    first_beta_product: View
    second_beta_product: View
    shape: Shape
    _program_boundary: ClassVar[OptimizerPortBoundary[Any, Any]]

    @property
    def program_identity(self) -> OptimizerResetProgramIdentity:
        return OptimizerResetProgramIdentity.RESET_COHORT_PRODUCTS

    @property
    def output_specs(self) -> tuple[Spec, ...]:
        boundary = self._program_boundary
        binary32 = boundary.dtypes[0]
        return cast(
            tuple[Spec, ...],
            tuple(
                boundary.construct_output(role=role, shape=self.shape, element_dtype=binary32)
                for role in ("first_beta_product", "second_beta_product")
            ),
        )

    @property
    def input_views(self) -> tuple[View, ...]:
        return self.first_beta_product, self.second_beta_product

    def _require_metadata(self) -> None:
        boundary = self._program_boundary
        require_reset_views(self.input_views, cast(type[View], boundary.view_type), boundary.error)
        if type(self.shape) is not boundary.shape_type or len(self.shape.dimensions) != 1:
            raise boundary.error("cohort product reset requires a rank-one shape")


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetQ8Fields[View, Shape: _ResetShape, Spec = object]:
    first_moment_code: View
    first_moment_scale: View
    second_moment_code: View
    second_moment_scale: View
    shape: Shape
    scale_shape: Shape
    axis: Literal[0, 1]
    fixed_indices: tuple[int, ...]
    touched_blocks: tuple[int, ...]

    _program_boundary: ClassVar[OptimizerPortBoundary[Any, Any]]
    _program_identities = (
        OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_ROW,
        OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_COLUMN,
    )

    @property
    def program_identity(self) -> OptimizerResetProgramIdentity:
        return self._program_identities[self.axis]

    @property
    def output_specs(self) -> tuple[Spec, ...]:
        boundary = self._program_boundary
        return cast(
            tuple[Spec, ...],
            reset_q8_outputs(
                (self.shape, self.scale_shape), boundary.dtypes, boundary.construct_output
            ),
        )

    def __post_init__(self) -> None:
        boundary = self._program_boundary
        require_reset_views(self.input_views, cast(type[View], boundary.view_type), boundary.error)
        axis = require_reset_axis(self.axis, boundary.error)
        self._require_metadata(axis, cast(type[Shape], boundary.shape_type), boundary.error)

    @property
    def moment_views(self) -> tuple[View, ...]:
        return (
            self.first_moment_code,
            self.first_moment_scale,
            self.second_moment_code,
            self.second_moment_scale,
        )

    @property
    def input_views(self) -> tuple[View, ...]:
        return self.moment_views

    def _require_metadata(
        self,
        axis: Literal[0, 1],
        shape_type: type[Shape],
        refusal: Callable[[str], Exception],
    ) -> None:
        if (
            type(self.shape) is not shape_type
            or len(self.shape.dimensions) != _MATRIX_RANK
            or type(self.scale_shape) is not shape_type
            or len(self.scale_shape.dimensions) != 1
        ):
            raise refusal("q8 reset shapes must be exact rank two and one")
        require_sorted_reset_indices(
            self.fixed_indices, self.shape.dimensions[axis], "indices", refusal
        )
        require_sorted_reset_indices(
            self.touched_blocks, self.scale_shape.checked_element_count, "touched blocks", refusal
        )
        if self.touched_blocks != touched_q8_blocks(
            self.shape.dimensions, axis, self.fixed_indices
        ):
            raise refusal("q8 reset touched blocks differ from the selected logical slices")


def require_reset_axis(axis: object, refusal: Callable[[str], Exception]) -> Literal[0, 1]:
    """Require exact integer axis 0 (row) or 1 (column); reject bool, float, None, or other."""

    if type(axis) is not int or axis not in (0, 1):
        raise refusal("optimizer reset axis must be 0 or 1")
    return 0 if axis == 0 else 1


def require_reset_rank_two[Shape: _ResetShape](
    shape: Shape,
    fixed_index: int,
    axis: int,
    shape_type: type[Shape],
    refusal: Callable[[str], Exception],
) -> None:
    """Retain exact native shape and non-bool index admission in the original order."""

    if type(shape) is not shape_type or len(shape.dimensions) != _MATRIX_RANK:
        raise refusal("optimizer reset requires an exact rank-two shape")
    if type(fixed_index) is not int or not 0 <= fixed_index < shape.dimensions[axis]:
        raise refusal("optimizer reset fixed index is outside its shape")


def require_reset_views[View](
    views: tuple[View, ...], view_type: type[View], refusal: Callable[[str], Exception]
) -> None:
    if any(type(view) is not view_type for view in views):
        raise refusal("optimizer reset inputs must be exact TensorViews")


def require_sorted_reset_indices(
    values: tuple[int, ...], maximum: int, role: str, refusal: Callable[[str], Exception]
) -> None:
    if (
        type(values) is not tuple
        or not values
        or any(type(value) is not int or not 0 <= value < maximum for value in values)
        or values != tuple(sorted(values))
        or len(set(values)) != len(values)
    ):
        raise refusal(f"optimizer reset {role} must be a sorted distinct bounded tuple")


def reset_q8_outputs[Shape, DataType, Spec](
    shapes: tuple[Shape, Shape],
    dtypes: tuple[DataType, DataType],
    construct: _OutputSpecFactory[Shape, DataType, Spec],
) -> tuple[Spec, ...]:
    shape, scale_shape = shapes
    binary32, uint8 = dtypes
    return (
        construct(role="first_moment_code", shape=shape, element_dtype=uint8),
        construct(role="first_moment_scale", shape=scale_shape, element_dtype=binary32),
        construct(role="second_moment_code", shape=shape, element_dtype=uint8),
        construct(role="second_moment_scale", shape=scale_shape, element_dtype=binary32),
    )
