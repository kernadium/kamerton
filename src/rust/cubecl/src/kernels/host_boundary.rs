//! Shared host-only validation for engine-local CubeCL graph probes.

use kamerton_device_support::host_boundary::HostBoundaryRole;

use crate::{CubeClGraphError, CubeClGraphTensorRole};

pub(crate) use kamerton_device_support::host_boundary::{
    HostTensorShape, RankTwoHostShape, first_nonfinite, host_dimension, require_count,
    validate_host_values,
};

impl HostBoundaryRole for CubeClGraphTensorRole {
    type Error = CubeClGraphError;

    fn invalid_rank(self, expected: usize, actual: usize) -> Self::Error {
        CubeClGraphError::InvalidRank {
            role: self,
            expected,
            actual,
        }
    }

    fn host_dimension_out_of_range(self, dimension: u64) -> Self::Error {
        CubeClGraphError::HostDimensionOutOfRange {
            role: self,
            dimension,
        }
    }

    fn host_element_count_out_of_range(self, element_count: u64) -> Self::Error {
        CubeClGraphError::HostElementCountOutOfRange {
            role: self,
            element_count,
        }
    }

    fn element_count_mismatch(self, expected: usize, actual: usize) -> Self::Error {
        CubeClGraphError::ElementCountMismatch {
            role: self,
            expected,
            actual,
        }
    }

    fn non_finite_host_input(self, index: usize) -> Self::Error {
        CubeClGraphError::NonFiniteHostInput { role: self, index }
    }
}
