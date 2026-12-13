//! Runner-owned binding of actual optimizer observations to diagnostics-owned read-only ports.

use crate::configuration::{AdmittedConfiguration, InitializationRecord, ParameterShapePlan};
use crate::diagnostics::{
    DiagnosticError, DiagnosticNumericSeries, DiagnosticOptimizerParameterSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
};
use crate::engine::ParameterRegistry;
use crate::optimizer::{self, OptimizerStateAndLedger, OptimizerStateBindings};
use kamerton_cryptography::Sha256;

#[cfg(test)]
mod when_optimizer_diagnostics_are_captured_tests;

/// Immutable authenticated logical optimizer evidence, isolated from the mutable live owner.
pub struct EducationalOptimizerDiagnosticSnapshot {
    configuration: String,
    variant: String,
    generation: String,
    identity: String,
    parameters: Box<[DiagnosticOptimizerParameterSnapshot]>,
    codebook: DiagnosticNumericSeries,
}

/// Captures the optimizer's real logical values through its existing typed authority boundary.
///
/// # Errors
/// Refuses invalid state/lineage/authority or diagnostic-domain violations without mutation.
pub fn capture_optimizer_diagnostics(
    configuration: &AdmittedConfiguration,
    registry: &ParameterRegistry,
    state: &OptimizerStateAndLedger,
    initialization: &InitializationRecord,
) -> Result<EducationalOptimizerDiagnosticSnapshot, DiagnosticError> {
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let parameters = super::optimizer_parameter_source::RegistryParameterSource::new(registry);
    let bindings = OptimizerStateBindings::new(&plan, configuration, &parameters)
        .map_err(|_| DiagnosticError::SnapshotBindingMismatch)?;
    let source = optimizer::capture_native_diagnostics(&bindings, state, initialization)
        .map_err(|_| DiagnosticError::SnapshotBindingMismatch)?;
    let mut identity = Sha256::new();
    identity.update(b"kamerton:rust_educational:optimizer-diagnostic:1\0");
    identity.update(configuration.configuration_sha256().as_bytes());
    identity.update(
        kamerton_host_optimizer::live_state_fingerprint("rust_educational", state).as_bytes(),
    );
    let parameters = source
        .parameters
        .iter()
        .map(|value| {
            DiagnosticOptimizerParameterSnapshot::new(
                DiagnosticNumericSeries::new(&value.first)?,
                DiagnosticNumericSeries::new(&value.second)?,
                DiagnosticNumericSeries::new(&value.first_product)?,
                DiagnosticNumericSeries::new(&value.second_product)?,
                value.blockwise,
            )
        })
        .collect::<Result<Box<[_]>, _>>()?;
    Ok(EducationalOptimizerDiagnosticSnapshot {
        configuration: configuration.configuration_sha256().into(),
        variant: state
            .optimizer_state()
            .optimizer_variant()
            .identifier()
            .into(),
        generation: state.optimizer_state().parameter_generation_id().into(),
        identity: identity.finalize_hex(),
        parameters,
        codebook: DiagnosticNumericSeries::new(&source.codebook)?,
    })
}

impl ReadOnlyDiagnosticOptimizerSnapshot for EducationalOptimizerDiagnosticSnapshot {
    fn configuration_sha256(&self) -> &str {
        &self.configuration
    }
    fn optimizer_variant_id(&self) -> &str {
        &self.variant
    }
    fn parameter_generation_id(&self) -> &str {
        &self.generation
    }
    fn snapshot_identity_sha256(&self) -> &str {
        &self.identity
    }
    fn first_moment_codebook(&self) -> Option<&DiagnosticNumericSeries> {
        Some(&self.codebook)
    }
    fn parameter_state(&self, index: usize) -> Option<&DiagnosticOptimizerParameterSnapshot> {
        self.parameters.get(index)
    }
}
