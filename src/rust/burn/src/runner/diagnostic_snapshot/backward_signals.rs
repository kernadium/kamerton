//! Private capture of already-produced parameter gradients and the actual scalar loss.
//!
//! No framework nonleaf capture is implemented here. A batch mean is a per-sample loss only
//! when the authenticated batch contains exactly one sample; general row losses stay unavailable.

use super::BurnDiagnosticCaptureError;
use crate::{BurnGraphBackwardResult, BurnGraphForwardResult, InitializedBurnEngine};
use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan};
use kamerton_diagnostics::{
    DiagnosticNumericSeries, DiagnosticSnapshotIdentity as SnapshotIdentity,
};

pub(super) struct BackwardSignals {
    pub(super) parameter_gradients: Box<[DiagnosticNumericSeries]>,
    pub(super) batch_identity: String,
    pub(super) batch_size: usize,
    pub(super) scalar_loss: DiagnosticNumericSeries,
}

pub(super) fn capture(
    configuration: &AdmittedConfiguration,
    engine: &InitializedBurnEngine,
    forward: &BurnGraphForwardResult,
    backward: &BurnGraphBackwardResult,
) -> Result<BackwardSignals, BurnDiagnosticCaptureError> {
    let registry = backward.gradient_registry();
    let workload = configuration
        .workload_configuration()
        .ok_or(BurnDiagnosticCaptureError::StateMismatch)?;
    require_authority(configuration, engine, forward, backward)?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    if registry.len() != plan.parameter_count() as usize {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let mut gradients = Vec::new();
    gradients
        .try_reserve_exact(registry.len())
        .map_err(|_| BurnDiagnosticCaptureError::AllocationFailed)?;
    for (index, entry) in registry.entries().iter().enumerate() {
        let descriptor = plan.descriptor(index as u64)?;
        if entry.canonical_name() != descriptor.canonical_name()
            || entry.shape() != descriptor.shape()
            || entry.values().len() != descriptor.shape().element_count() as usize
        {
            return Err(BurnDiagnosticCaptureError::StateMismatch);
        }
        gradients.push(series(entry.values())?);
    }
    let mut batch_identity = String::new();
    batch_identity
        .try_reserve_exact(registry.batch_identity().len())
        .map_err(|_| BurnDiagnosticCaptureError::AllocationFailed)?;
    batch_identity.push_str(registry.batch_identity());
    Ok(BackwardSignals {
        parameter_gradients: gradients.into_boxed_slice(),
        batch_identity,
        batch_size: workload.batch_size() as usize,
        scalar_loss: series(&[backward.loss()])?,
    })
}

fn require_authority(
    configuration: &AdmittedConfiguration,
    engine: &InitializedBurnEngine,
    forward: &BurnGraphForwardResult,
    backward: &BurnGraphBackwardResult,
) -> Result<(), BurnDiagnosticCaptureError> {
    let registry = backward.gradient_registry();
    let workload = configuration
        .workload_configuration()
        .ok_or(BurnDiagnosticCaptureError::StateMismatch)?;
    if configuration.configuration_sha256() != engine.configuration_sha256()
        || configuration.model_configuration() != &engine.model_configuration()
        || registry.configuration_sha256() != engine.configuration_sha256()
        || registry.source_parameter_generation_id() != engine.parameter_generation_id()
        || forward.parameter_generation_id() != engine.parameter_generation_id()
        || registry.batch_identity() != forward.batch_identity()
        || !backward.matches_forward(forward)
        || forward.output_shape().dimensions()[0] != workload.batch_size() as u64
    {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    Ok(())
}

impl BackwardSignals {
    pub(super) fn per_sample_losses(&self) -> Option<&DiagnosticNumericSeries> {
        (self.batch_size == 1).then_some(&self.scalar_loss)
    }

    pub(super) fn append_identity(&self, identity: &mut SnapshotIdentity) {
        identity.append_text("actual_private_backward_observed");
        identity.append_text(&self.batch_identity);
        identity.append_text(&self.batch_size.to_string());
        identity.append_series("actual_batch_mean_loss", &self.scalar_loss);
        for (index, gradient) in self.parameter_gradients.iter().enumerate() {
            identity.append_series(&format!("parameter_gradient:{index}"), gradient);
        }
    }
}

fn series(values: &[f32]) -> Result<DiagnosticNumericSeries, BurnDiagnosticCaptureError> {
    let mut wide = Vec::new();
    wide.try_reserve_exact(values.len())
        .map_err(|_| BurnDiagnosticCaptureError::AllocationFailed)?;
    wide.extend(values.iter().map(|value| f64::from(*value)));
    DiagnosticNumericSeries::new(&wide).map_err(|error| {
        BurnDiagnosticCaptureError::numeric_refusal(error, &wide, "actual backward value")
    })
}

#[cfg(test)]
mod when_actual_backward_values_are_bound_tests;
