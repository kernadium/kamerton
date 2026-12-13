//! Privately owned immutable optimizer-state structures.

pub use super::resident::OptimizerMomentStorageKind;
use crate::configuration::{OptimizerVariant, ParameterShapeDescriptor};
use kamerton_contracts::v1::TensorShape;

/// Closed logical Adam moment roles for blockwise-q8 zero codes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerMomentKind {
    /// The first raw moment.
    First,
    /// The uncentered second raw moment.
    Second,
}

#[derive(Debug)]
enum MomentPayload {
    Binary32(Vec<f32>),
    BlockwiseQ8 {
        moment_kind: OptimizerMomentKind,
        codes: Vec<u8>,
        scales: Vec<f32>,
    },
}

/// One immutable privately owned Adam moment representation.
#[derive(Debug)]
pub struct OptimizerMomentStorage {
    payload: MomentPayload,
}

impl OptimizerMomentStorage {
    pub(super) fn binary32(values: Vec<f32>) -> Self {
        Self {
            payload: MomentPayload::Binary32(values),
        }
    }

    pub(super) fn blockwise_q8(
        moment_kind: OptimizerMomentKind,
        codes: Vec<u8>,
        scales: Vec<f32>,
    ) -> Self {
        Self {
            payload: MomentPayload::BlockwiseQ8 {
                moment_kind,
                codes,
                scales,
            },
        }
    }

    /// Returns the closed storage representation.
    #[must_use]
    pub const fn storage_kind(&self) -> OptimizerMomentStorageKind {
        match self.payload {
            MomentPayload::Binary32(_) => OptimizerMomentStorageKind::Binary32,
            MomentPayload::BlockwiseQ8 { .. } => OptimizerMomentStorageKind::BlockwiseQ8,
        }
    }

    /// Returns binary32 values only for binary32 storage.
    #[must_use]
    pub fn binary32_values(&self) -> Option<&[f32]> {
        match &self.payload {
            MomentPayload::Binary32(values) => Some(values),
            MomentPayload::BlockwiseQ8 { .. } => None,
        }
    }

    /// Returns q8 codes only for blockwise-q8 storage.
    #[must_use]
    pub fn blockwise_q8_codes(&self) -> Option<&[u8]> {
        match &self.payload {
            MomentPayload::BlockwiseQ8 { codes, .. } => Some(codes),
            MomentPayload::Binary32(_) => None,
        }
    }

    /// Returns q8 binary32 scales only for blockwise-q8 storage.
    #[must_use]
    pub fn blockwise_q8_scales(&self) -> Option<&[f32]> {
        match &self.payload {
            MomentPayload::BlockwiseQ8 { scales, .. } => Some(scales),
            MomentPayload::Binary32(_) => None,
        }
    }

    /// Returns the logical moment role only for blockwise-q8 storage.
    #[must_use]
    pub const fn blockwise_q8_moment_kind(&self) -> Option<OptimizerMomentKind> {
        match self.payload {
            MomentPayload::BlockwiseQ8 { moment_kind, .. } => Some(moment_kind),
            MomentPayload::Binary32(_) => None,
        }
    }
}

/// Complete first and second moment state for one canonical parameter.
#[derive(Debug)]
pub struct OptimizerParameterMomentState {
    descriptor: ParameterShapeDescriptor,
    first_moment: OptimizerMomentStorage,
    second_moment: OptimizerMomentStorage,
}

impl OptimizerParameterMomentState {
    pub(super) fn new(
        descriptor: ParameterShapeDescriptor,
        first_moment: OptimizerMomentStorage,
        second_moment: OptimizerMomentStorage,
    ) -> Self {
        Self {
            descriptor,
            first_moment,
            second_moment,
        }
    }

    /// Returns the exact canonical GRAPH-001 parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        self.descriptor.canonical_name()
    }

    /// Returns the shared logical shape of both moments.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.descriptor.shape()
    }

    /// Returns the privately owned first-moment representation.
    #[must_use]
    pub const fn first_moment(&self) -> &OptimizerMomentStorage {
        &self.first_moment
    }

    /// Returns the privately owned second-moment representation.
    #[must_use]
    pub const fn second_moment(&self) -> &OptimizerMomentStorage {
        &self.second_moment
    }
}

#[derive(Debug)]
enum OptimizerPayload {
    AdamW32(Vec<OptimizerParameterMomentState>),
    HybridBlockwiseAdamW8Bit(Vec<OptimizerParameterMomentState>),
}

impl OptimizerPayload {
    fn new(variant: OptimizerVariant, entries: Vec<OptimizerParameterMomentState>) -> Self {
        match variant {
            OptimizerVariant::AdamW32 => Self::AdamW32(entries),
            OptimizerVariant::HybridBlockwiseAdamW8Bit => Self::HybridBlockwiseAdamW8Bit(entries),
        }
    }

    const fn variant(&self) -> OptimizerVariant {
        match self {
            Self::AdamW32(_) => OptimizerVariant::AdamW32,
            Self::HybridBlockwiseAdamW8Bit(_) => OptimizerVariant::HybridBlockwiseAdamW8Bit,
        }
    }

    fn entries(&self) -> &[OptimizerParameterMomentState] {
        match self {
            Self::AdamW32(entries) | Self::HybridBlockwiseAdamW8Bit(entries) => entries,
        }
    }
}

/// Dense per-cohort beta products and the non-correction update receipt.
#[derive(Debug)]
pub struct UpdateCohortAgeState {
    first_beta_product: Vec<f32>,
    second_beta_product: Vec<f32>,
    update_count: u64,
}

impl UpdateCohortAgeState {
    pub(super) fn fresh(first_beta_product: Vec<f32>, second_beta_product: Vec<f32>) -> Self {
        Self::from_persisted(first_beta_product, second_beta_product, 0)
    }

    pub(super) fn from_persisted(
        first_beta_product: Vec<f32>,
        second_beta_product: Vec<f32>,
        update_count: u64,
    ) -> Self {
        Self {
            first_beta_product,
            second_beta_product,
            update_count,
        }
    }

    /// Returns the dense first-beta product vector.
    #[must_use]
    pub fn first_beta_product(&self) -> &[f32] {
        &self.first_beta_product
    }

    /// Returns the dense second-beta product vector.
    #[must_use]
    pub fn second_beta_product(&self) -> &[f32] {
        &self.second_beta_product
    }

    /// Returns the number of completed non-correction optimizer updates.
    #[must_use]
    pub const fn update_count(&self) -> u64 {
        self.update_count
    }
}

/// Complete tagged optimizer state bound to one authenticated parameter generation.
#[derive(Debug)]
pub struct OptimizerState {
    payload: OptimizerPayload,
    cohort_ages: UpdateCohortAgeState,
    parameter_generation_id: String,
    persisted_descriptor: Option<super::OptimizerStateArtifact>,
    continuation_compatibility: Option<crate::configuration::OptimizerStateCompatibility>,
    source_state_configuration_sha256: Option<String>,
}

impl OptimizerState {
    pub(super) fn fresh(
        variant: OptimizerVariant,
        entries: Vec<OptimizerParameterMomentState>,
        cohort_ages: UpdateCohortAgeState,
        parameter_generation_id: String,
    ) -> Self {
        Self {
            payload: OptimizerPayload::new(variant, entries),
            cohort_ages,
            parameter_generation_id,
            persisted_descriptor: None,
            continuation_compatibility: None,
            source_state_configuration_sha256: None,
        }
    }

    /// Returns the closed optimizer variant bound by the payload subtype.
    #[must_use]
    pub const fn optimizer_variant(&self) -> OptimizerVariant {
        self.payload.variant()
    }

    /// Returns the complete parameter moment states in GRAPH-001 order.
    #[must_use]
    pub fn parameter_states(&self) -> &[OptimizerParameterMomentState] {
        self.payload.entries()
    }

    /// Returns the dense OPT-AGE-001 state.
    #[must_use]
    pub const fn cohort_ages(&self) -> &UpdateCohortAgeState {
        &self.cohort_ages
    }

    /// Returns the authenticated lowercase SHA-256 parameter-generation identity.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }

    /// Returns the producer identity of the consumed authenticated state, including after mutation.
    #[must_use]
    pub fn source_state_configuration_sha256(&self) -> Option<&str> {
        self.source_state_configuration_sha256.as_deref()
    }

    pub(super) fn persisted_descriptor(&self) -> Option<&super::OptimizerStateArtifact> {
        self.persisted_descriptor.as_ref()
    }

    pub(super) fn with_persisted_descriptor(
        mut self,
        descriptor: super::OptimizerStateArtifact,
    ) -> Self {
        self.source_state_configuration_sha256 = Some(descriptor.configuration_sha256().to_owned());
        self.continuation_compatibility = Some(descriptor.optimizer_state_compatibility().clone());
        self.persisted_descriptor = Some(descriptor);
        self
    }

    pub(super) fn after_mutation(mut self, source: &Self) -> Self {
        self.source_state_configuration_sha256 = source.source_state_configuration_sha256.clone();
        self.continuation_compatibility = source.continuation_compatibility.clone();
        self
    }

    pub(super) fn require_mutation_compatibility(
        &self,
        plan: &crate::configuration::ParameterShapePlan,
        configuration: &crate::configuration::OptimizerConfiguration,
    ) -> Result<(), super::OptimizerStateCodecError> {
        if let Some(compatibility) = &self.continuation_compatibility
            && let Some(field) =
                compatibility.first_mutation_mismatch(plan.model_configuration(), configuration)?
        {
            return Err(super::OptimizerStateCodecError::CompatibilityMismatch(
                field,
            ));
        }
        Ok(())
    }
}
