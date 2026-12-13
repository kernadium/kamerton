//! Closed graph-only or training configuration record.

use super::{
    ExecutionConfiguration, ModelConfiguration, OptimizerConfiguration, WorkloadConfiguration,
};

/// One immutable complete configuration record.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfigurationRecord {
    model_configuration: ModelConfiguration,
    optimizer_configuration: Option<OptimizerConfiguration>,
    execution_configuration: ExecutionConfiguration,
    workload_configuration: Option<WorkloadConfiguration>,
}

impl ConfigurationRecord {
    /// Creates one record from already validated concern values.
    pub const fn new(
        model_configuration: ModelConfiguration,
        optimizer_configuration: Option<OptimizerConfiguration>,
        execution_configuration: ExecutionConfiguration,
        workload_configuration: Option<WorkloadConfiguration>,
    ) -> Self {
        Self {
            model_configuration,
            optimizer_configuration,
            execution_configuration,
            workload_configuration,
        }
    }

    /// Returns the model configuration.
    pub const fn model_configuration(&self) -> &ModelConfiguration {
        &self.model_configuration
    }

    /// Returns the optional training optimizer configuration.
    pub const fn optimizer_configuration(&self) -> Option<&OptimizerConfiguration> {
        self.optimizer_configuration.as_ref()
    }

    /// Returns the engine-neutral execution configuration.
    pub const fn execution_configuration(&self) -> &ExecutionConfiguration {
        &self.execution_configuration
    }

    /// Returns the explicit workload, absent for operations without a batch.
    pub const fn workload_configuration(&self) -> Option<&WorkloadConfiguration> {
        self.workload_configuration.as_ref()
    }
}
