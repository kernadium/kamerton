//! Consumer-owned allocation boundary for optimizer-resident state tensors.

use core::fmt;

pub use kamerton_host_optimizer::resident::{
    OptimizerStateInitialValue, OptimizerStateTensorDescriptor,
};

/// One refusal from an optimizer-owned allocation provider.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStateAllocationError {
    /// A required element or byte extent cannot be represented by the provider.
    ExtentUnrepresentable,
    /// Provider-owned allocation metadata could not be reserved.
    AllocationFailed,
    /// The provider rejected or failed a complete allocation transaction.
    Runtime {
        /// Stable operation context owned by the provider.
        operation: &'static str,
        /// Provider detail retained for diagnosis.
        detail: String,
    },
}

impl fmt::Display for OptimizerStateAllocationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExtentUnrepresentable => {
                formatter.write_str("optimizer state allocation extent is not representable")
            }
            Self::AllocationFailed => {
                formatter.write_str("optimizer state allocation metadata could not be reserved")
            }
            Self::Runtime { operation, detail } => {
                write!(
                    formatter,
                    "optimizer allocation {operation} failed: {detail}"
                )
            }
        }
    }
}

impl std::error::Error for OptimizerStateAllocationError {}

/// Consumer-owned port for fresh optimizer tensor allocation and initialization.
///
/// Implementations may use a device runtime, but the optimizer facade sees only this narrow typed
/// boundary. A successful [`Self::synchronize`] is required before a complete state is returned.
pub trait OptimizerStateAllocationPort {
    /// Provider-owned allocation retained by the optimizer state.
    type Allocation;

    /// Allocates and initializes one complete tensor without publishing optimizer state.
    ///
    /// # Errors
    ///
    /// Returns a typed extent or provider refusal.
    fn allocate(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        initial_value: OptimizerStateInitialValue,
    ) -> Result<Self::Allocation, OptimizerStateAllocationError>;

    /// Synchronizes every allocation issued for the current private candidate.
    ///
    /// # Errors
    ///
    /// Returns a provider refusal before the optimizer state becomes observable.
    fn synchronize(&self) -> Result<(), OptimizerStateAllocationError>;
}

/// Consumer-owned port for uploading one already-authenticated optimizer-state candidate.
///
/// The optimizer facade supplies exact semantic descriptors and canonical payload bytes. A
/// provider retains those bytes in fresh private allocations; it cannot adopt or replace a live
/// state through this boundary.
pub trait OptimizerStateLoadPort: OptimizerStateAllocationPort {
    /// Uploads one complete tensor payload to a fresh provider-owned allocation.
    ///
    /// # Errors
    ///
    /// Returns a typed extent, descriptor, allocation, or runtime refusal.
    fn upload(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        payload: &[u8],
    ) -> Result<Self::Allocation, OptimizerStateAllocationError>;
}

/// Consumer-owned port for explicit read-only materialization of resident optimizer state.
///
/// This boundary is not available to training arithmetic. It synchronizes resident state and
/// returns canonical little-endian payload bytes only to [`super::dump_state()`] or an explicitly
/// requested diagnostic snapshot. Neither consumer may adopt state through this port.
pub trait OptimizerStateDumpPort {
    /// Provider-owned allocation retained by the optimizer state.
    type Allocation;

    /// Synchronizes the complete resident state before explicit readback begins.
    ///
    /// # Errors
    ///
    /// Returns a provider refusal before any requested member becomes observable.
    fn synchronize_checkpoint(&self) -> Result<(), OptimizerStateAllocationError>;

    /// Materializes one exact tensor as canonical little-endian TensorPack payload bytes.
    ///
    /// # Errors
    ///
    /// Returns a typed descriptor, extent, allocation, or runtime refusal.
    fn readback(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        allocation: &Self::Allocation,
    ) -> Result<Vec<u8>, OptimizerStateAllocationError>;
}
