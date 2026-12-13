//! The real opt-in reverse completes immutable intermediate diagnostic evidence.

use super::{CubeClDiagnosticRuntimeEvidence, capture_diagnostic_snapshot};
use crate::engine::optimizer_reset_test_support::reset_configuration;
use crate::engine::{CubeClGraphTarget, dump_state};
use crate::runner::when_training_state_is_composed_tests::training_from_configuration;
use cubecl::cpu::CpuDevice;
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, OptimizerVariant, WorkloadConfiguration,
    configuration_sha256, serialize_configuration,
};
use kamerton_contracts::v1::TensorShape;
use kamerton_diagnostics::{
    DiagnosticEvidenceDisposition, DiagnosticLayerSignal, DiagnosticNeuronSignal,
    ReadOnlyDiagnosticEngineSnapshot, inspect,
};
use std::error::Error;

#[test]
fn should_publish_actual_optional_signals_when_selected_reverse_is_captured()
-> Result<(), Box<dyn Error>> {
    // Given: an actual training owner, three independent samples, and selected one-use reverse.
    let configuration = configuration()?;
    let mut state = training_from_configuration(&cubecl::Device::Cpu(CpuDevice), configuration)?;
    let shape = TensorShape::new(&[3, 2])?;
    let forward = state.forward(
        &shape,
        &[0.25, -0.5, 0.5, 0.125, -0.25, 0.75],
        "actual-capture",
    )?;
    let backward = state.backward_with_diagnostics(
        &forward,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.0, 0.125, 0.5, -0.25, 0.375, 0.0625],
        },
        "actual-capture",
    )?;
    let before = dump_state(state.engine())?;

    // When: the immutable snapshot and existing shared diagnostics consume only retained values.
    let evidence = || {
        Some(CubeClDiagnosticRuntimeEvidence::new(
            &forward,
            Some(&backward),
        ))
    };
    let captured = capture_diagnostic_snapshot(&state, evidence())?;
    let second = capture_diagnostic_snapshot(&state, evidence())?;
    let inspection = inspect(captured.inspection_request(state.configuration()))?;

    // Then: actual optional gradient/loss evidence is present, stable, and read-only.
    assert_eq!(
        captured.engine_snapshot_identity_sha256(),
        second.engine_snapshot_identity_sha256()
    );
    assert_eq!(
        captured
            .engine
            .per_sample_losses()
            .ok_or("missing losses")?
            .values()
            .len(),
        3
    );
    check_signals(
        &captured,
        state.configuration().model_configuration().block_count() as usize,
    );
    for field in [
        "per_neuron.gradient_statistics",
        "per_neuron.error_correlation_score",
    ] {
        let metrics = inspection
            .metrics()
            .iter()
            .filter(|metric| metric.field().field_id().ends_with(field))
            .collect::<Vec<_>>();
        assert!(!metrics.is_empty());
        assert!(
            metrics
                .iter()
                .all(|metric| metric.disposition() == DiagnosticEvidenceDisposition::Observed)
        );
    }
    assert_eq!(before, dump_state(state.engine())?);
    Ok(())
}

fn check_signals(captured: &super::CubeClDiagnosticSnapshot, blocks: usize) {
    for block in 0..blocks {
        assert!(
            captured
                .engine
                .neuron_signal(block, DiagnosticNeuronSignal::Gradient)
                .is_some()
        );
        assert!(
            captured
                .engine
                .layer_signal(block, DiagnosticLayerSignal::ActivationGradient)
                .is_some()
        );
    }
    assert!(
        captured
            .engine
            .layer_signal(blocks, DiagnosticLayerSignal::ActivationGradient)
            .is_some()
    );
}

fn configuration() -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let base = reset_configuration(2, 3, OptimizerVariant::AdamW32)?;
    let record = ConfigurationRecord::new(
        *base.model_configuration(),
        base.optimizer_configuration().copied(),
        base.execution_configuration().clone(),
        Some(WorkloadConfiguration::new(
            3,
            base.workload_configuration()
                .ok_or("workload")?
                .loss_identity(),
        )?),
    );
    let bytes = serialize_configuration(&record)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &configuration_sha256(&bytes),
    )?)
}
