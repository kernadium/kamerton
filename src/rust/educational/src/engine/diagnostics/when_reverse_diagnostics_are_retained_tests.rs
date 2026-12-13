//! Opt-in actual reverse retention controls against the unchanged ordinary path.

use rstest::rstest;
use std::error::Error;

use super::super::graph_execution::graph_test_support::{
    binary32, engine, small_graph_configuration, unsigned32,
};
use super::super::{
    GraphBackwardResult, GraphInputGradient, GraphTarget, backward,
    backward_with_diagnostic_retention, forward,
};
use crate::diagnostics::{
    DiagnosticEvidenceDisposition, DiagnosticInspectionRequest, DiagnosticLayerSignal,
    DiagnosticNeuronSignal, ReadOnlyDiagnosticEngineSnapshot, inspect,
};
use crate::kernels::EducationalExecutionProfile;
use crate::runner::capture_diagnostics;

#[rstest]
#[case::fp32_mse(EducationalExecutionProfile::Binary32Diagnostic, false)]
#[case::bf16_mse(EducationalExecutionProfile::BFloat16Conformance, false)]
#[case::fp32_ce(EducationalExecutionProfile::Binary32Diagnostic, true)]
#[case::bf16_ce(EducationalExecutionProfile::BFloat16Conformance, true)]
fn should_retain_actual_intermediate_gradients_without_changing_the_reverse_trajectory(
    #[case] profile: EducationalExecutionProfile,
    #[case] cross_entropy: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: equal independent engine owners and the same exact configuration, input and target.
    let configuration = small_graph_configuration(profile, cross_entropy)?;
    let mut ordinary = engine(*configuration.model_configuration())?;
    let mut selected = engine(*configuration.model_configuration())?;
    let input = binary32(&[1.0, -0.5, 0.25, 2.0, -1.0, 0.75], &[3, 2])?;
    let targets = binary32(&[0.0; 6], &[3, 2])?;
    let classes = unsigned32(&[0, 1, 0], &[3])?;
    let target = if cross_entropy {
        GraphTarget::SoftmaxCrossEntropy(classes.view()?)
    } else {
        GraphTarget::MeanSquaredError(targets.view()?)
    };
    let workload = *configuration
        .workload_configuration()
        .ok_or("workload absent")?;
    let ordinary_forward = forward(&mut ordinary, workload, &input.view()?, "batch", profile)?;
    let selected_forward = forward(&mut selected, workload, &input.view()?, "batch", profile)?;

    // When: ordinary and explicitly selected reverse consume equal one-use authorities.
    let baseline = backward(&mut ordinary, &ordinary_forward, &target, "batch")?;
    let actual =
        backward_with_diagnostic_retention(&mut selected, &selected_forward, &target, "batch")?;
    let snapshot =
        capture_diagnostics(&configuration, &selected, &selected_forward, Some(&actual))?;
    let inspection = inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &snapshot,
        None,
    ))?;

    // Then: every published trajectory bit agrees, and only actual selected intermediate evidence exists.
    assert_trajectory_equal(&baseline, &actual)?;
    assert!(baseline.diagnostic_signals.is_none());
    assert!(actual.diagnostic_signals.is_some());
    assert!(
        snapshot
            .neuron_signal(0, DiagnosticNeuronSignal::Gradient)
            .is_some()
    );
    for layer in 0..2 {
        assert!(
            snapshot
                .layer_signal(layer, DiagnosticLayerSignal::ActivationGradient)
                .is_some()
        );
    }
    assert_eq!(
        snapshot.per_sample_losses().map(|losses| losses.len()),
        Some(3)
    );
    let gradient = inspection
        .metrics()
        .iter()
        .find(|cell| {
            cell.subject_id().canonical_identity() == "per_neuron:0:0"
                && cell.field().field_id().ends_with(".gradient_statistics")
        })
        .ok_or("gradient cell absent")?;
    assert_eq!(
        gradient.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    assert!(
        backward_with_diagnostic_retention(&mut selected, &selected_forward, &target, "batch")
            .is_err()
    );
    Ok(())
}

fn assert_trajectory_equal(
    baseline: &GraphBackwardResult,
    actual: &GraphBackwardResult,
) -> Result<(), Box<dyn Error>> {
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(baseline.loss().values()), bits(actual.loss().values()));
    for (left, right) in baseline
        .gradient_registry()
        .entries()
        .iter()
        .zip(actual.gradient_registry().entries())
    {
        assert_eq!(left.canonical_name(), right.canonical_name());
        assert_eq!(bits(left.tensor().values()), bits(right.tensor().values()));
    }
    match (baseline.input_gradient(), actual.input_gradient()) {
        (GraphInputGradient::Binary32(left), GraphInputGradient::Binary32(right)) => {
            assert_eq!(bits(left.values()), bits(right.values()));
        }
        (GraphInputGradient::BFloat16(left), GraphInputGradient::BFloat16(right)) => {
            assert_eq!(
                left.values()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                right
                    .values()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
            );
        }
        _ => return Err("reverse precision changed".into()),
    }
    Ok(())
}
