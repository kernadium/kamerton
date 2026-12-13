//! Configuration-owned live authorities for optimizer-state persistence.

use super::{OptimizerParameterSource, OptimizerStateCodecError};
use crate::configuration::{
    AdmittedConfiguration, OptimizerConfiguration, OptimizerStateCompatibility, ParameterShapePlan,
};

/// Immutable live authorities required by one optimizer-state persistence operation.
pub struct OptimizerStateBindings<'authority> {
    pub(super) parameter_plan: &'authority ParameterShapePlan,
    pub(super) optimizer_configuration: OptimizerConfiguration,
    pub(super) configuration_sha256: String,
    pub(super) compatibility: OptimizerStateCompatibility,
    pub(super) parameter_source: &'authority dyn OptimizerParameterSource,
}

impl<'authority> OptimizerStateBindings<'authority> {
    /// Captures independently derived configuration identities and borrows the live parameters.
    ///
    /// # Errors
    /// Returns a typed refusal for graph-only configuration or a plan from another model.
    pub fn new(
        parameter_plan: &'authority ParameterShapePlan,
        configuration: &AdmittedConfiguration,
        parameter_source: &'authority dyn OptimizerParameterSource,
    ) -> Result<Self, OptimizerStateCodecError> {
        if parameter_plan.model_configuration() != configuration.model_configuration() {
            return Err(OptimizerStateCodecError::CompatibilityMismatch(
                "model_sha256",
            ));
        }
        let compatibility = OptimizerStateCompatibility::derive(configuration)?;
        let optimizer_configuration = *configuration.optimizer_configuration().ok_or(
            crate::configuration::ConfigurationError::Semantic(
                "optimizer state requires training configuration",
            ),
        )?;
        Ok(Self {
            parameter_plan,
            optimizer_configuration,
            compatibility,
            configuration_sha256: configuration.configuration_sha256().to_owned(),
            parameter_source,
        })
    }

    /// Returns the configuration-owned parameter plan.
    #[must_use]
    pub const fn parameter_plan(&self) -> &ParameterShapePlan {
        self.parameter_plan
    }

    /// Returns the validated optimizer configuration.
    #[must_use]
    pub const fn optimizer_configuration(&self) -> &OptimizerConfiguration {
        &self.optimizer_configuration
    }

    /// Returns the authenticated destination configuration identity.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the independently derived target continuation identity.
    #[must_use]
    pub const fn optimizer_state_compatibility(&self) -> &OptimizerStateCompatibility {
        &self.compatibility
    }
}
