//! Shared host-only validation for engine-local Burn graph probes.

use kamerton_device_support::host_boundary::HostBoundaryRole;

use crate::{BurnGraphError, BurnGraphTensorRole};

pub(crate) use kamerton_device_support::host_boundary::{HostTensorShape, require_count};
#[cfg(any(feature = "cpu", feature = "rocm", test))]
pub(crate) use kamerton_device_support::host_boundary::{RankTwoHostShape, validate_host_values};

impl HostBoundaryRole for BurnGraphTensorRole {
    type Error = BurnGraphError;

    fn invalid_rank(self, expected: usize, actual: usize) -> Self::Error {
        BurnGraphError::InvalidRank {
            role: self,
            expected,
            actual,
        }
    }

    fn host_dimension_out_of_range(self, dimension: u64) -> Self::Error {
        BurnGraphError::HostDimensionOutOfRange {
            role: self,
            dimension,
        }
    }

    fn host_element_count_out_of_range(self, element_count: u64) -> Self::Error {
        BurnGraphError::HostElementCountOutOfRange {
            role: self,
            element_count,
        }
    }

    fn element_count_mismatch(self, expected: usize, actual: usize) -> Self::Error {
        BurnGraphError::ElementCountMismatch {
            role: self,
            expected,
            actual,
        }
    }

    fn non_finite_host_input(self, index: usize) -> Self::Error {
        BurnGraphError::NonFiniteHostInput { role: self, index }
    }
}
