//! Explicit materialization of one complete rust_burn optimizer request and candidate for comparison.

use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant};

use crate::optimizer::OptimizerState;

use crate::backend_adapter::{BurnOptimizerAllocation, BurnOptimizerContext};
use crate::engine::BurnGradientRegistry;
use crate::runner::BurnOptimizerStepCandidate;

use super::encoding::{ComparisonTensorPacks, materialize_comparison_tensorpacks};
use super::{BurnOptimizerComparisonExportError, copy_text};

/// Exact authenticated request and result values needed by the existing TOL-001 comparator.
///
/// This is an explicit inspection boundary: it materializes source parameters, gradients, source
/// optimizer state, and every candidate tensor. It is never used by the resident training path.
/// rust_burn apply is currently all-active, so a consumer reconstructs the canonical request with
/// `ALL_COHORTS_ACTIVE`. The consumer derives canonical parameter fingerprints from the two
/// parameter TensorPacks; the rust_burn-local next-generation identity remains provenance, not a
/// replacement for that canonical fingerprint.
///
/// The consumer remains responsible for deriving a matching golden and tolerance asset from this
/// exact request and for supplying truthful executed-route bindings. These bytes are candidate
/// evidence and are never official goldens.
#[derive(Debug)]
pub struct BurnOptimizerComparisonExport {
    configuration_bytes: Vec<u8>,
    configuration_sha256: String,
    source_parameter_generation_id: String,
    parameter_generation_id: String,
    batch_identity: String,
    optimizer_variant: OptimizerVariant,
    source_parameter_tensorpack: Vec<u8>,
    gradient_tensorpack: Vec<u8>,
    source_optimizer_state_tensorpack: Vec<u8>,
    parameter_tensorpack: Vec<u8>,
    optimizer_state_tensorpack: Vec<u8>,
}

impl BurnOptimizerComparisonExport {
    /// Returns the exact authenticated canonical configuration bytes consumed by the step.
    #[must_use]
    pub fn configuration_bytes(&self) -> &[u8] {
        &self.configuration_bytes
    }

    /// Returns the exact configuration identity authenticated by the optimizer step.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the exact parameter generation consumed by the optimizer step.
    #[must_use]
    pub fn source_parameter_generation_id(&self) -> &str {
        &self.source_parameter_generation_id
    }

    /// Returns rust_burn's engine-local identity for the complete next parameter generation.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }

    /// Returns the caller-authenticated input-plus-target identity consumed by the step.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.batch_identity
    }

    /// Returns the exact mandatory optimizer variant used by the step.
    #[must_use]
    pub const fn optimizer_variant(&self) -> OptimizerVariant {
        self.optimizer_variant
    }

    /// Returns the complete source fp32 master-parameter TensorPack.
    #[must_use]
    pub fn source_parameter_tensorpack(&self) -> &[u8] {
        &self.source_parameter_tensorpack
    }

    /// Returns the complete source-generation fp32 gradient TensorPack.
    #[must_use]
    pub fn gradient_tensorpack(&self) -> &[u8] {
        &self.gradient_tensorpack
    }

    /// Returns the complete source optimizer-state TensorPack.
    #[must_use]
    pub fn source_optimizer_state_tensorpack(&self) -> &[u8] {
        &self.source_optimizer_state_tensorpack
    }

    /// Returns the complete candidate fp32 master-parameter TensorPack.
    #[must_use]
    pub fn parameter_tensorpack(&self) -> &[u8] {
        &self.parameter_tensorpack
    }

    /// Returns the complete candidate optimizer-state TensorPack.
    #[must_use]
    pub fn optimizer_state_tensorpack(&self) -> &[u8] {
        &self.optimizer_state_tensorpack
    }
}

/// Materializes one exact rust_burn request/result pair for the existing canonical optimizer comparator.
///
/// The complete device inventory is read in one Burn transaction after all configuration,
/// generation, batch, variant, name, and shape authorities join. Canonical records are encoded
/// only after every returned tensor has the exact descriptor and a finite fp32 payload. No file is
/// written and no partial result becomes observable on refusal.
///
/// # Errors
///
/// Returns a typed configuration, authority, inventory, allocation, device-read, payload, or
/// TensorPack refusal.
pub fn export_optimizer_step_for_comparison(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    gradients: &BurnGradientRegistry,
    source_state: &OptimizerState<BurnOptimizerAllocation>,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<BurnOptimizerComparisonExport, BurnOptimizerComparisonExportError> {
    let configuration_bytes = configuration.serialize()?;
    authenticate_inputs(configuration, context, gradients, source_state, candidate)?;
    let ComparisonTensorPacks {
        source_parameters,
        gradients,
        source_optimizer_state,
        candidate_parameters,
        candidate_optimizer_state,
    } = materialize_comparison_tensorpacks(context, gradients, source_state, candidate)?;
    Ok(BurnOptimizerComparisonExport {
        configuration_bytes,
        configuration_sha256: copy_text(candidate.configuration_sha256())?,
        source_parameter_generation_id: copy_text(candidate.source_parameter_generation_id())?,
        parameter_generation_id: copy_text(candidate.parameter_generation_id())?,
        batch_identity: copy_text(candidate.batch_identity())?,
        optimizer_variant: candidate.optimizer_state().optimizer_variant(),
        source_parameter_tensorpack: source_parameters,
        gradient_tensorpack: gradients,
        source_optimizer_state_tensorpack: source_optimizer_state,
        parameter_tensorpack: candidate_parameters,
        optimizer_state_tensorpack: candidate_optimizer_state,
    })
}

fn authenticate_inputs(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    gradients: &BurnGradientRegistry,
    source_state: &OptimizerState<BurnOptimizerAllocation>,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<(), BurnOptimizerComparisonExportError> {
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or(BurnOptimizerComparisonExportError::InventoryMismatch)?;
    let engine = context.engine;
    let source_generation = engine.parameter_generation_id().as_str();
    authenticate_authorities(
        configuration,
        engine,
        gradients,
        source_state,
        candidate,
        source_generation,
    )?;
    authenticate_inventory_counts(engine, gradients, source_state, candidate)?;
    if optimizer.optimizer_variant() != source_state.optimizer_variant()
        || optimizer.optimizer_variant() != candidate.optimizer_state().optimizer_variant()
    {
        return Err(BurnOptimizerComparisonExportError::InventoryMismatch);
    }
    authenticate_parameter_descriptors(engine, gradients, source_state, candidate)
}

fn authenticate_authorities(
    configuration: &AdmittedConfiguration,
    engine: &crate::engine::InitializedBurnEngine,
    gradients: &BurnGradientRegistry,
    source_state: &OptimizerState<BurnOptimizerAllocation>,
    candidate: &BurnOptimizerStepCandidate,
    source_generation: &str,
) -> Result<(), BurnOptimizerComparisonExportError> {
    if configuration.configuration_sha256() != engine.configuration_sha256()
        || configuration.configuration_sha256() != gradients.configuration_sha256()
        || configuration.configuration_sha256() != candidate.configuration_sha256()
        || source_generation != gradients.source_parameter_generation_id().as_str()
        || source_generation != source_state.parameter_generation_id()
        || source_generation != candidate.source_parameter_generation_id()
        || gradients.batch_identity() != candidate.batch_identity()
    {
        return Err(BurnOptimizerComparisonExportError::InventoryMismatch);
    }
    Ok(())
}

fn authenticate_inventory_counts(
    engine: &crate::engine::InitializedBurnEngine,
    gradients: &BurnGradientRegistry,
    source_state: &OptimizerState<BurnOptimizerAllocation>,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<(), BurnOptimizerComparisonExportError> {
    if engine.parameter_registry().len() != gradients.len()
        || engine.parameter_registry().len() != source_state.parameter_states().len()
        || engine.parameter_registry().len() != candidate.parameters().len()
        || engine.parameter_registry().len() != candidate.optimizer_state().parameter_states().len()
    {
        return Err(BurnOptimizerComparisonExportError::InventoryMismatch);
    }
    Ok(())
}

fn authenticate_parameter_descriptors(
    engine: &crate::engine::InitializedBurnEngine,
    gradients: &BurnGradientRegistry,
    source_state: &OptimizerState<BurnOptimizerAllocation>,
    candidate: &BurnOptimizerStepCandidate,
) -> Result<(), BurnOptimizerComparisonExportError> {
    for (((parameter, gradient), source_moments), (candidate_parameter, candidate_moments)) in
        engine
            .parameter_registry()
            .entries()
            .iter()
            .zip(gradients.entries())
            .zip(source_state.parameter_states())
            .zip(
                candidate
                    .parameters()
                    .iter()
                    .zip(candidate.optimizer_state().parameter_states()),
            )
    {
        let name = parameter.canonical_name();
        let shape = parameter.shape();
        if gradient.canonical_name() != name
            || gradient.shape() != shape
            || source_moments.parameter_descriptor().canonical_name() != name
            || source_moments.parameter_descriptor().shape() != shape
            || candidate_parameter.descriptor().canonical_name() != name
            || candidate_parameter.descriptor().shape() != shape
            || candidate_moments.parameter_descriptor().canonical_name() != name
            || candidate_moments.parameter_descriptor().shape() != shape
        {
            return Err(BurnOptimizerComparisonExportError::InventoryMismatch);
        }
    }
    Ok(())
}
