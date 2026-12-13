//! rust_burn adapters over Burn-owned devices and engine registries.

use core::fmt;
use std::rc::Rc;

use crate::engine::InitializedBurnEngine;
use crate::optimizer::{
    OptimizerParameterDescriptor, OptimizerParameterSource, OptimizerParameterSourceError,
};

#[cfg(any(feature = "cpu", feature = "rocm"))]
mod optimizer;
#[cfg(all(test, feature = "cpu"))]
pub(crate) use optimizer::when_nonfinite_step_is_gated_tests::detected_step_failure;

#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub(crate) use crate::test_support::training_configuration;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use optimizer::BurnOptimizerAllocation;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub(crate) use optimizer::authenticate_step_completion_boundary;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub(crate) use optimizer::read_device_status;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use optimizer::{
    BurnOptimizerProgramCache, BurnOptimizerResetPort, BurnOptimizerStepPort,
};

/// Refusal while binding an rust_burn adapter to an initialized engine.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BurnOptimizerAdapterError {
    /// The engine is not owned by either admitted native backend route.
    WrongRuntimeRoute,
}

impl fmt::Display for BurnOptimizerAdapterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongRuntimeRoute => formatter
                .write_str("Burn optimizer allocation requires an explicit Burn autodiff runtime"),
        }
    }
}

impl std::error::Error for BurnOptimizerAdapterError {}

/// rust_burn adapter context over one initialized immutable parameter generation and Burn device.
#[derive(Debug)]
pub struct BurnOptimizerContext<'engine> {
    pub(super) engine: &'engine InitializedBurnEngine,
    program_cache: Rc<BurnOptimizerProgramCache>,
}

impl<'engine> BurnOptimizerContext<'engine> {
    /// Binds the adapter to one initialized selected-backend engine.
    ///
    /// # Errors
    ///
    /// Refuses a host-only initialized engine before observing or allocating device state.
    pub fn new(engine: &'engine InitializedBurnEngine) -> Result<Self, BurnOptimizerAdapterError> {
        if !engine.uses_selected_runtime() {
            return Err(BurnOptimizerAdapterError::WrongRuntimeRoute);
        }
        Ok(Self {
            engine,
            program_cache: Rc::new(BurnOptimizerProgramCache::default()),
        })
    }

    pub(crate) fn with_program_cache(
        engine: &'engine InitializedBurnEngine,
        program_cache: Rc<BurnOptimizerProgramCache>,
    ) -> Result<Self, BurnOptimizerAdapterError> {
        if !engine.uses_selected_runtime() {
            return Err(BurnOptimizerAdapterError::WrongRuntimeRoute);
        }
        Ok(Self {
            engine,
            program_cache,
        })
    }
}

impl OptimizerParameterSource for BurnOptimizerContext<'_> {
    fn parameter_count(&self) -> Result<u64, OptimizerParameterSourceError> {
        u64::try_from(self.engine.parameter_registry().len())
            .map_err(|_error| OptimizerParameterSourceError::AllocationFailed)
    }

    fn parameter_generation_id(&self) -> Result<String, OptimizerParameterSourceError> {
        copy_parameter_text(self.engine.parameter_generation_id().as_str())
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerParameterDescriptor, OptimizerParameterSourceError> {
        let index = usize::try_from(index)
            .map_err(|_error| OptimizerParameterSourceError::IndexOutOfRange)?;
        let entry = self
            .engine
            .parameter_registry()
            .entries()
            .get(index)
            .ok_or(OptimizerParameterSourceError::IndexOutOfRange)?;
        Ok(OptimizerParameterDescriptor::new(
            copy_parameter_text(entry.canonical_name())?,
            entry.shape().clone(),
        ))
    }
}

fn copy_parameter_text(value: &str) -> Result<String, OptimizerParameterSourceError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| OptimizerParameterSourceError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
