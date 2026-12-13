//! Optimizer-owned state containers parameterized by one backend allocation type.

use kamerton_configuration::{
    ConfigurationError, ModelConfiguration, OptimizerConfiguration, OptimizerStateCompatibility,
    OptimizerVariant,
};
pub use kamerton_dtypes::BlockwiseQ8MomentKind as OptimizerMomentKind;
use kamerton_host_optimizer::resident::ResidentOptimizerState;
pub use kamerton_host_optimizer::resident::{
    OptimizerBlockwiseQ8MomentState, OptimizerMomentState, OptimizerMomentStorageKind,
    OptimizerParameterMomentState, OptimizerStateTensor,
    ResidentCohortAgeState as OptimizerCohortAgeState,
};

/// Complete optimizer-owned state bound to one parameter generation.
pub struct OptimizerState<Allocation> {
    core: ResidentOptimizerState<Allocation>,
    update_count_value: u64,
    cohort_mappings: Box<[super::device_bindings::ParameterCohortMapping]>,
    persisted_artifact: Option<super::load_artifact::OptimizerStateArtifact>,
    continuation_compatibility: Option<OptimizerStateCompatibility>,
    source_state_configuration_sha256: Option<String>,
}

impl<Allocation> OptimizerState<Allocation> {
    pub(crate) const fn new(
        optimizer_variant: OptimizerVariant,
        parameter_states: Box<[OptimizerParameterMomentState<Allocation>]>,
        cohort_ages: OptimizerCohortAgeState<Allocation>,
        cohort_mappings: Box<[super::device_bindings::ParameterCohortMapping]>,
        parameter_generation_id: String,
    ) -> Self {
        Self {
            core: ResidentOptimizerState::new(
                optimizer_variant,
                parameter_states,
                cohort_ages,
                parameter_generation_id,
            ),
            update_count_value: 0,
            cohort_mappings,
            persisted_artifact: None,
            continuation_compatibility: None,
            source_state_configuration_sha256: None,
        }
    }

    pub(crate) fn cohort_mapping(
        &self,
        index: usize,
    ) -> Option<super::device_bindings::ParameterCohortMapping> {
        self.cohort_mappings.get(index).copied()
    }

    pub(crate) fn cohort_mappings(&self) -> &[super::device_bindings::ParameterCohortMapping] {
        &self.cohort_mappings
    }

    /// Returns the exact authenticated optimizer variant.
    #[must_use]
    pub const fn optimizer_variant(&self) -> OptimizerVariant {
        self.core.optimizer_variant()
    }

    /// Returns all moment pairs in GRAPH-001 parameter order.
    #[must_use]
    pub fn parameter_states(&self) -> &[OptimizerParameterMomentState<Allocation>] {
        self.core.parameter_states()
    }

    /// Returns the complete dense cohort-age state.
    #[must_use]
    pub const fn cohort_ages(&self) -> &OptimizerCohortAgeState<Allocation> {
        self.core.cohort_ages()
    }

    /// Returns the authenticated host mirror of `optimizer_state.update_count`.
    #[must_use]
    pub const fn update_count_value(&self) -> u64 {
        self.update_count_value
    }

    pub(crate) const fn with_update_count(mut self, update_count_value: u64) -> Self {
        self.update_count_value = update_count_value;
        self
    }

    /// Returns the exact source parameter-generation identity.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        self.core.parameter_generation_id()
    }

    /// Returns the authenticated producing configuration, including after a native mutation.
    #[must_use]
    pub fn source_state_configuration_sha256(&self) -> Option<&str> {
        self.source_state_configuration_sha256.as_deref()
    }

    pub(super) fn persisted_artifact(
        &self,
    ) -> Option<&super::load_artifact::OptimizerStateArtifact> {
        self.persisted_artifact.as_ref()
    }

    pub(super) fn with_persisted_artifact(
        mut self,
        artifact: super::load_artifact::OptimizerStateArtifact,
    ) -> Self {
        self.source_state_configuration_sha256 = Some(artifact.configuration_sha256().to_owned());
        self.continuation_compatibility = Some(artifact.compatibility().clone());
        self.persisted_artifact = Some(artifact);
        self
    }

    pub(crate) fn after_mutation(mut self, source: &Self) -> Self {
        self.update_count_value = source.update_count_value;
        self.continuation_compatibility = source.continuation_compatibility.clone();
        self.source_state_configuration_sha256 = source.source_state_configuration_sha256.clone();
        self
    }

    pub(crate) fn first_mutation_mismatch(
        &self,
        model: &ModelConfiguration,
        optimizer: &OptimizerConfiguration,
    ) -> Result<Option<&'static str>, ConfigurationError> {
        match &self.continuation_compatibility {
            Some(compatibility) => compatibility.first_mutation_mismatch(model, optimizer),
            None => Ok(None),
        }
    }
}
