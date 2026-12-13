//! Backend-neutral allocation boundary for rust_burn-resident optimizer state.

use core::fmt;

pub use kamerton_host_optimizer::resident::{
    OptimizerStateInitialValue, OptimizerStateTensorDescriptor,
};

/// Immutable configuration and parameter-generation anchor observed by an allocation adapter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerStateAllocationAuthority {
    configuration_sha256: String,
    parameter_generation_id: String,
}

impl OptimizerStateAllocationAuthority {
    /// Owns one adapter-observed authority pair.
    #[must_use]
    pub const fn new(configuration_sha256: String, parameter_generation_id: String) -> Self {
        Self {
            configuration_sha256,
            parameter_generation_id,
        }
    }

    /// Returns the exact authenticated configuration identity.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the exact engine-owned parameter-generation identity.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }
}

/// One refusal from a consumer-owned optimizer allocation adapter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStateAllocationError {
    /// A descriptor cannot be represented by the adapter.
    UnsupportedDescriptor,
    /// Adapter-owned metadata allocation failed.
    AllocationFailed,
    /// Device allocation, initialization, or synchronization failed.
    Runtime {
        /// Stable operation context.
        operation: &'static str,
        /// Provider detail retained for diagnosis.
        detail: String,
    },
}

impl fmt::Display for OptimizerStateAllocationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedDescriptor => {
                formatter.write_str("optimizer state descriptor is unsupported by this adapter")
            }
            Self::AllocationFailed => {
                formatter.write_str("optimizer adapter metadata allocation failed")
            }
            Self::Runtime { operation, detail } => {
                write!(formatter, "optimizer adapter {operation} failed: {detail}")
            }
        }
    }
}

impl std::error::Error for OptimizerStateAllocationError {}

/// Consumer-owned port for fresh private optimizer-state allocation.
///
/// The optimizer sees no Burn or vendor-runtime type. A complete candidate is observable only
/// after [`Self::synchronize`] and a second authority check both succeed.
pub trait OptimizerStateAllocationPort {
    /// Provider-owned resident allocation retained by the optimizer state.
    type Allocation;

    /// Observes the immutable engine/configuration anchor for this private candidate.
    ///
    /// # Errors
    ///
    /// Returns a typed adapter refusal when the authority cannot be observed.
    fn authority(&self)
    -> Result<OptimizerStateAllocationAuthority, OptimizerStateAllocationError>;

    /// Allocates and initializes one complete private tensor.
    ///
    /// # Errors
    ///
    /// Returns a typed descriptor, allocation, or runtime refusal.
    fn allocate(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        initial_value: OptimizerStateInitialValue,
    ) -> Result<Self::Allocation, OptimizerStateAllocationError>;

    /// Waits for every allocation issued for this candidate.
    ///
    /// # Errors
    ///
    /// Returns a runtime refusal before a complete state can be published.
    fn synchronize(&self) -> Result<(), OptimizerStateAllocationError>;
}

/// Consumer-owned port for uploading an already-authenticated optimizer-state tensor.
///
/// The optimizer owns semantic descriptors and complete canonical payloads. The adapter may create
/// fresh resident storage, but cannot adopt it into a live runner through this boundary.
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) trait OptimizerStateLoadPort: OptimizerStateAllocationPort {
    /// Uploads one exact little-endian payload into a fresh private allocation.
    ///
    /// # Errors
    ///
    /// Returns a descriptor, extent, allocation, or runtime refusal.
    fn upload(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        payload: &[u8],
    ) -> Result<Self::Allocation, OptimizerStateAllocationError>;
}
