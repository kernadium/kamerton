//! Real engine evidence controls; no synthetic implementation of the diagnostic port.

use rstest::rstest;
use std::error::Error;

use super::super::graph_execution::graph_state::{ForwardState, RetainedForwardState};
use super::super::graph_execution::graph_test_support::{
    binary32, engine, small_graph_configuration,
};
use super::super::{GraphTarget, ParameterGenerationId, backward, dump_state, forward};
use crate::diagnostics::{
    DiagnosticError, DiagnosticEvidenceDisposition, DiagnosticInspectionRequest,
    DiagnosticLayerSignal, DiagnosticNeuronSignal, ReadOnlyDiagnosticEngineSnapshot, inspect,
};
use crate::kernels::{EducationalExecutionProfile, KernelStorage};
use crate::runner::{EducationalDiagnosticSnapshot, capture_diagnostics};

#[rstest]
#[case::fp32(EducationalExecutionProfile::Binary32Diagnostic)]
#[case::bf16(EducationalExecutionProfile::BFloat16Conformance)]
fn should_capture_actual_stores_and_matching_gradients_without_changing_one_use_execution(
    #[case] profile: EducationalExecutionProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: one actual graph owner and its retained exact compute stores.
    let configuration = small_graph_configuration(profile, false)?;
    let mut owner = engine(*configuration.model_configuration())?;
    let before_parameters = dump_state(&owner, configuration.model_configuration())?;
    let input = binary32(&[1.0, -0.5, 0.25, 2.0, -1.0, 0.75], &[3, 2])?;
    let target = binary32(&[0.0; 6], &[3, 2])?;
    let result = forward(
        &mut owner,
        *configuration
            .workload_configuration()
            .ok_or("workload absent")?,
        &input.view()?,
        "actual-batch",
        profile,
    )?;

    // When: explicit immutable capture precedes and follows ordinary one-use backward.
    let before = capture_diagnostics(&configuration, &owner, &result, None)?;
    let repeated = capture_diagnostics(&configuration, &owner, &result, None)?;
    match &result.state {
        RetainedForwardState::Binary32(state) => assert_forward_stores(&before, state)?,
        RetainedForwardState::BFloat16(state) => assert_forward_stores(&before, state)?,
    }
    let reverse = backward(
        &mut owner,
        &result,
        &GraphTarget::MeanSquaredError(target.view()?),
        "actual-batch",
    )?;
    let after = capture_diagnostics(&configuration, &owner, &result, Some(&reverse))?;
    let inspection = inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &after,
        None,
    ))?;

    // Then: capture preserves parameter bits, authority, actual stores, and honest missing fields.
    assert_eq!(
        before.snapshot_identity_sha256(),
        repeated.snapshot_identity_sha256()
    );
    assert_ne!(
        before.snapshot_identity_sha256(),
        after.snapshot_identity_sha256()
    );
    assert_eq!(before.parameters, after.parameters);
    assert_eq!(before.activations, after.activations);
    assert_eq!(before.gates, after.gates);
    assert_eq!(before.layers, after.layers);
    assert_eq!(
        before_parameters.bytes(),
        dump_state(&owner, configuration.model_configuration())?.bytes(),
    );
    assert_gradients_and_missing_fields(&before, &after, &reverse)?;
    assert_inspection_dispositions(&inspection)?;
    assert!(
        backward(
            &mut owner,
            &result,
            &GraphTarget::MeanSquaredError(target.view()?),
            "actual-batch",
        )
        .is_err()
    );
    Ok(())
}

fn assert_gradients_and_missing_fields(
    before: &EducationalDiagnosticSnapshot,
    after: &EducationalDiagnosticSnapshot,
    reverse: &super::super::GraphBackwardResult,
) -> Result<(), Box<dyn Error>> {
    for (index, gradient) in reverse.gradient_registry().entries().iter().enumerate() {
        let observed = after.parameter_gradient(index).ok_or("gradient absent")?;
        let expected: Vec<_> = gradient
            .tensor()
            .values()
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        assert_eq!(observed.values(), expected);
        assert!(before.parameter_gradient(index).is_none());
    }
    assert!(after.per_sample_losses().is_none());
    assert!(
        after
            .neuron_signal(0, DiagnosticNeuronSignal::Gradient)
            .is_none()
    );
    assert!(
        after
            .layer_signal(0, DiagnosticLayerSignal::ActivationGradient)
            .is_none()
    );
    Ok(())
}

fn assert_inspection_dispositions(
    inspection: &crate::diagnostics::DiagnosticInspection,
) -> Result<(), Box<dyn Error>> {
    for (field, expected) in [
        (
            "activation_statistics",
            DiagnosticEvidenceDisposition::Observed,
        ),
        (
            "gradient_statistics",
            DiagnosticEvidenceDisposition::NoEvidence,
        ),
    ] {
        let metric = inspection
            .metrics()
            .iter()
            .find(|metric| {
                metric.subject_id().canonical_identity() == "per_neuron:0:0"
                    && metric.field().field_id().ends_with(&format!(".{field}"))
            })
            .ok_or("inspection cell absent")?;
        assert_eq!(metric.disposition(), expected);
    }
    Ok(())
}

fn assert_forward_stores<Element: KernelStorage>(
    snapshot: &EducationalDiagnosticSnapshot,
    state: &ForwardState<Element>,
) -> Result<(), Box<dyn Error>> {
    let values = |tensor: &crate::data_type::Tensor<Element>| -> Result<Vec<f64>, Box<dyn Error>> {
        tensor
            .values()
            .iter()
            .map(|value| Ok(f64::from(value.load()?)))
            .collect()
    };
    for block in &state.blocks {
        let index = block.block_number;
        assert_eq!(
            snapshot.activations[index].values().values(),
            values(&block.gated_activation)?
        );
        assert_eq!(
            snapshot.gates[index].values().values(),
            values(block.gate_projection.result())?
        );
        assert_eq!(
            snapshot.layers[index].values().values(),
            values(&block.next_residual_stream)?
        );
    }
    assert_eq!(
        snapshot.layers[state.blocks.len()].values().values(),
        values(state.final_normalization.normalized())?,
    );
    Ok(())
}

#[test]
fn should_refuse_cross_graph_configuration_and_stale_generation_without_mutating_evidence()
-> Result<(), Box<dyn Error>> {
    // Given: a completed reverse and a new allocation with identical batch and parameter identity.
    let configuration =
        small_graph_configuration(EducationalExecutionProfile::Binary32Diagnostic, false)?;
    let mut owner = engine(*configuration.model_configuration())?;
    let input = binary32(&[1.0; 6], &[3, 2])?;
    let target = binary32(&[0.0; 6], &[3, 2])?;
    let workload = *configuration
        .workload_configuration()
        .ok_or("workload absent")?;
    let old = forward(
        &mut owner,
        workload,
        &input.view()?,
        "same-batch",
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let reverse = backward(
        &mut owner,
        &old,
        &GraphTarget::MeanSquaredError(target.view()?),
        "same-batch",
    )?;
    let snapshot = capture_diagnostics(&configuration, &owner, &old, Some(&reverse))?;
    let new = forward(
        &mut owner,
        workload,
        &input.view()?,
        "same-batch",
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // When: stale authority, a mismatched actual source allocation, profile, and generation enter capture.
    assert_eq!(
        capture_diagnostics(&configuration, &owner, &old, None).err(),
        Some(DiagnosticError::SnapshotBindingMismatch)
    );
    assert_eq!(
        capture_diagnostics(&configuration, &owner, &new, Some(&reverse)).err(),
        Some(DiagnosticError::SnapshotBindingMismatch)
    );
    let other = small_graph_configuration(EducationalExecutionProfile::BFloat16Conformance, false)?;
    assert_eq!(
        capture_diagnostics(&other, &owner, &new, None).err(),
        Some(DiagnosticError::EngineConfigurationMismatch)
    );
    let identity = snapshot.snapshot_identity_sha256().to_owned();
    owner = owner.with_authenticated_generation(ParameterGenerationId::parse("a".repeat(64))?);
    assert_eq!(
        capture_diagnostics(&configuration, &owner, &old, Some(&reverse)).err(),
        Some(DiagnosticError::SnapshotBindingMismatch)
    );

    // Then: immutable previously captured evidence still has its original identity and stores.
    assert_eq!(snapshot.snapshot_identity_sha256(), identity);
    assert!(
        snapshot
            .neuron_signal(0, DiagnosticNeuronSignal::Activation)
            .is_some()
    );
    assert!(snapshot.parameter_gradient(0).is_some());
    Ok(())
}
