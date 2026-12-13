//! Shared refusal mapping for direct host tensor conversion across Burn and CubeCL.

use core::marker::PhantomData;

use kamerton_dtypes::{ScalarConversionError, TensorConversionError, TensorConversionErrorMapping};

use crate::host_boundary::HostBoundaryRole;

/// Engine-specific role, stage, and nonfinite-materialization constructor for direct tensor
/// conversion refusal mapping.
pub trait TensorConversionTarget {
    /// Engine tensor role type used by host-boundary validation.
    type Role: HostBoundaryRole;
    /// Engine stage type identifying materialized nonfinite conversion results.
    type Stage: Copy;
    /// Role reported when source host validation fails.
    const SOURCE_ROLE: Self::Role;
    /// Stage reported when a converted output value overflows to nonfinite.
    const RESULT_STAGE: Self::Stage;

    /// Constructs the engine refusal for a nonfinite converted result element.
    fn non_finite_materialized(
        stage: Self::Stage,
        index: usize,
    ) -> <Self::Role as HostBoundaryRole>::Error;
}

/// Shared [`TensorConversionErrorMapping`] adapter parameterized by an engine's
/// [`TensorConversionTarget`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetTensorConversionErrorMap<Target>(PhantomData<Target>);

impl<Target: TensorConversionTarget> TensorConversionErrorMapping
    for TargetTensorConversionErrorMap<Target>
{
    type Error = <Target::Role as HostBoundaryRole>::Error;

    fn map(error: TensorConversionError) -> Self::Error {
        map_tensor_conversion_error(
            error,
            Target::SOURCE_ROLE,
            Target::RESULT_STAGE,
            Target::non_finite_materialized,
        )
    }
}

/// Maps one shared [`TensorConversionError`] into an engine graph error for `role` and `stage`.
pub fn map_tensor_conversion_error<Role: HostBoundaryRole, Stage>(
    error: TensorConversionError,
    role: Role,
    stage: Stage,
    non_finite_materialized: impl FnOnce(Stage, usize) -> Role::Error,
) -> Role::Error {
    match error {
        TensorConversionError::HostDimensionOutOfRange { dimension } => {
            role.host_dimension_out_of_range(dimension)
        }
        TensorConversionError::HostElementCountOutOfRange { element_count } => {
            role.host_element_count_out_of_range(element_count)
        }
        TensorConversionError::ElementCountMismatch { expected, actual } => {
            role.element_count_mismatch(expected, actual)
        }
        TensorConversionError::Scalar {
            error: ScalarConversionError::NonFiniteSource,
            index,
        } => role.non_finite_host_input(index),
        TensorConversionError::Scalar {
            error: ScalarConversionError::NonFiniteResult,
            index,
        } => non_finite_materialized(stage, index),
    }
}

#[cfg(test)]
mod when_tensor_conversion_errors_are_mapped_tests {
    use super::*;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum MappingRole {
        Source,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum MappingStage {
        Result,
    }

    #[derive(Debug, Eq, PartialEq)]
    struct MappedError {
        kind: &'static str,
        first: u64,
        second: u64,
    }

    impl HostBoundaryRole for MappingRole {
        type Error = MappedError;

        fn invalid_rank(self, expected: usize, actual: usize) -> Self::Error {
            MappedError {
                kind: "rank",
                first: expected as u64,
                second: actual as u64,
            }
        }

        fn host_dimension_out_of_range(self, dimension: u64) -> Self::Error {
            MappedError {
                kind: "dimension",
                first: dimension,
                second: 0,
            }
        }

        fn host_element_count_out_of_range(self, element_count: u64) -> Self::Error {
            MappedError {
                kind: "element_count",
                first: element_count,
                second: 0,
            }
        }

        fn element_count_mismatch(self, expected: usize, actual: usize) -> Self::Error {
            MappedError {
                kind: "mismatch",
                first: expected as u64,
                second: actual as u64,
            }
        }

        fn non_finite_host_input(self, index: usize) -> Self::Error {
            MappedError {
                kind: "non_finite_input",
                first: index as u64,
                second: 0,
            }
        }
    }

    #[test]
    fn should_preserve_every_shared_tensor_conversion_refusal_variant() {
        // Given: all five TensorConversionError variants.
        let map = |error| {
            map_tensor_conversion_error(
                error,
                MappingRole::Source,
                MappingStage::Result,
                |_stage, index| MappedError {
                    kind: "non_finite_materialized",
                    first: index as u64,
                    second: 0,
                },
            )
        };
        // When: each shared conversion refusal is mapped to the engine error type.
        let observed = [
            map(TensorConversionError::HostDimensionOutOfRange { dimension: 9 }),
            map(TensorConversionError::HostElementCountOutOfRange { element_count: 11 }),
            map(TensorConversionError::ElementCountMismatch {
                expected: 4,
                actual: 3,
            }),
            map(TensorConversionError::Scalar {
                error: ScalarConversionError::NonFiniteSource,
                index: 2,
            }),
            map(TensorConversionError::Scalar {
                error: ScalarConversionError::NonFiniteResult,
                index: 5,
            }),
        ];
        // Then: each maps to the exact corresponding engine error variant.
        assert_eq!(
            observed,
            [
                MappedError {
                    kind: "dimension",
                    first: 9,
                    second: 0,
                },
                MappedError {
                    kind: "element_count",
                    first: 11,
                    second: 0,
                },
                MappedError {
                    kind: "mismatch",
                    first: 4,
                    second: 3,
                },
                MappedError {
                    kind: "non_finite_input",
                    first: 2,
                    second: 0,
                },
                MappedError {
                    kind: "non_finite_materialized",
                    first: 5,
                    second: 0,
                },
            ]
        );
    }
}
