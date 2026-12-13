"""Native-bound optimizer parameter requests and their original metadata admission."""

from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, cast

from kamerton_python_shared.optimizer.program.metadata import (
    OptimizerProgramBoundary,
    ParameterUpdateScalarValues,
    ValidatedProgramOutputSpecFields,
    hybrid_parameter_output_specs,
    uniform_program_output_specs,
)
from kamerton_python_shared.optimizer.state.custody import CohortActivity


class _ParameterProgramAdmission[View, Shape, Scalars, Identity, Spec]:
    """Apply native metadata and activity admission in their unchanged order."""

    __slots__ = ()
    _program_boundary: ClassVar[OptimizerProgramBoundary[Any, Any, Any, Any]]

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

    def __post_init__(self) -> None:
        boundary = self._boundary()
        self._require_metadata(boundary)
        boundary.authenticate_activity(
            cast(_CohortActivity, self).cohort_activity,
            cast(
                _ProductExtent, cast(_ParameterProducts[View], self).first_beta_product
            ).descriptor.storage_extent_elements,
        )

    def _require_metadata(
        self,
        boundary: OptimizerProgramBoundary[
            View, ParameterUpdateScalarValues, Identity, ValidatedProgramOutputSpecFields[Any, Any]
        ],
    ) -> None:
        raise NotImplementedError


@dataclass(frozen=True, slots=True, kw_only=True)
class AdamWParameterRequestFields[
    View,
    Shape,
    Scalars,
    Identity = object,
    Spec = object,
](_ParameterProgramAdmission[View, Shape, Scalars, Identity, Spec]):
    parameter: View
    gradient: View
    first_moment: View
    second_moment: View
    first_beta_product: View
    second_beta_product: View
    shape: Shape
    scalars: Scalars

    @property
    def program_identity(self) -> Identity:
        return self._boundary().adamw32_identity

    @property
    def output_specs(self) -> tuple[Spec, ...]:
        boundary = self._boundary()
        return cast(
            tuple[Spec, ...],
            uniform_program_output_specs(
                ("parameter", "first_moment", "second_moment"),
                self.shape,
                boundary.dtypes[0],
                boundary.construct_output,
            ),
        )

    def _require_metadata(
        self,
        boundary: OptimizerProgramBoundary[
            View, ParameterUpdateScalarValues, Identity, ValidatedProgramOutputSpecFields[Any, Any]
        ],
    ) -> None:
        if type(self.shape) is not boundary.shape_type or (
            type(self.scalars) is not boundary.scalar_type
        ):
            raise boundary.error("AdamW32 request metadata must use exact types")
        if any(type(view) is not boundary.view_type for view in self.input_views):
            raise boundary.error("AdamW32 request inputs must be exact TensorViews")

    @property
    def input_views(self) -> tuple[View, ...]:
        return (
            self.parameter,
            self.gradient,
            self.first_moment,
            self.second_moment,
            self.first_beta_product,
            self.second_beta_product,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class HybridParameterRequestFields[
    View,
    Shape,
    Scalars,
    Identity = object,
    Spec = object,
](_ParameterProgramAdmission[View, Shape, Scalars, Identity, Spec]):
    parameter: View
    gradient: View
    first_moment_code: View
    first_moment_scale: View
    second_moment_code: View
    second_moment_scale: View
    first_beta_product: View
    second_beta_product: View
    shape: Shape
    scale_shape: Shape
    scalars: Scalars

    @property
    def program_identity(self) -> Identity:
        return self._boundary().hybrid_identity

    @property
    def output_specs(self) -> tuple[Spec, ...]:
        boundary = self._boundary()
        return cast(
            tuple[Spec, ...],
            hybrid_parameter_output_specs(
                self.shape, self.scale_shape, boundary.dtypes, boundary.construct_output
            ),
        )

    def _require_metadata(
        self,
        boundary: OptimizerProgramBoundary[
            View, ParameterUpdateScalarValues, Identity, ValidatedProgramOutputSpecFields[Any, Any]
        ],
    ) -> None:
        if (
            type(self.shape) is not boundary.shape_type
            or type(self.scale_shape) is not boundary.shape_type
            or type(self.scalars) is not boundary.scalar_type
        ):
            raise boundary.error("hybrid request metadata must use exact types")
        if any(type(view) is not boundary.view_type for view in self.input_views):
            raise boundary.error("hybrid request inputs must be exact TensorViews")

    @property
    def input_views(self) -> tuple[View, ...]:
        return (
            self.parameter,
            self.gradient,
            self.first_moment_code,
            self.first_moment_scale,
            self.second_moment_code,
            self.second_moment_scale,
            self.first_beta_product,
            self.second_beta_product,
        )


class _CohortActivity(Protocol):
    @property
    def cohort_activity(self) -> CohortActivity: ...


class _StorageExtent(Protocol):
    @property
    def storage_extent_elements(self) -> int: ...


class _ProductExtent(Protocol):
    @property
    def descriptor(self) -> _StorageExtent: ...


class _ParameterProducts[View](Protocol):
    @property
    def first_beta_product(self) -> View: ...
