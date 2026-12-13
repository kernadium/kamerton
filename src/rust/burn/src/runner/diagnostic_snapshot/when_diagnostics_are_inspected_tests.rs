//! Physical behavior tests for explicit rust_burn diagnostic capture and shared inspection.

use std::error::Error;

use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::TensorShape;
use kamerton_diagnostics::{
    DiagnosticEvidenceDisposition, DiagnosticInspection, DiagnosticUnavailableReasonCode,
};

use super::capture_diagnostic_snapshot;
use crate::backend_adapter::training_configuration;
use crate::engine::{dump_state, initialize_rocm_unregistered};
use crate::inspect;

#[test]
fn should_capture_adam_state_without_consuming_forward_authority() -> Result<(), Box<dyn Error>> {
    // Given: a live AdamW32 state with one latest unconsumed graph-forward authority.
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let shape = TensorShape::new(&[2, 2])?;
    let forward = state.forward(&shape, &[0.25, -0.5, 0.5, -0.25], "diagnostic-adam")?;
    let before = dump_state(state.engine())?;
    let generation = state.engine().parameter_generation_id().clone();

    // When: the explicit diagnostic boundary captures twice and shared inspection consumes one.
    let first = capture_diagnostic_snapshot(&state)?;
    let second = capture_diagnostic_snapshot(&state)?;
    let inspection = inspect(first.inspection_request(state.configuration()))?;

    // Then: parameter and optimizer evidence is stable while absent runtime payloads are explicit.
    assert_eq!(
        first.engine_snapshot_identity_sha256(),
        second.engine_snapshot_identity_sha256()
    );
    assert_eq!(
        first.optimizer_snapshot_identity_sha256(),
        second.optimizer_snapshot_identity_sha256()
    );
    assert_eq!(
        metric(&inspection, "per_weight_block:0:0", "moment_norms")?.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    assert_eq!(
        finite_bits(metric(&inspection, "per_weight_block:0:0", "moment_norms")?)?,
        [0_u64, 0_u64]
    );
    let unavailable = metric(&inspection, "per_neuron:0:0", "activation_statistics")?;
    assert_eq!(
        unavailable.disposition(),
        DiagnosticEvidenceDisposition::NoEvidence
    );
    assert_eq!(
        unavailable
            .unavailable_reason()
            .map(kamerton_diagnostics::DiagnosticUnavailableReason::value),
        Some(DiagnosticUnavailableReasonCode::ActivationSourceUnavailable)
    );
    assert_eq!(state.engine().parameter_generation_id(), &generation);
    assert_eq!(
        state.activation_cache().map(|cache| cache.batch_identity()),
        Some("diagnostic-adam")
    );
    assert_eq!(forward.parameter_generation_id(), &generation);
    assert_eq!(before, dump_state(state.engine())?);
    Ok(())
}

#[test]
fn should_decode_complete_hybrid_q8_state_when_inspection_is_requested()
-> Result<(), Box<dyn Error>> {
    // Given: a complete initialized hybrid-q8 state containing both q8 and binary32 moments.
    let configuration = training_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let state = crate::test_support::training_state(configuration, engine)?;
    let before = dump_state(state.engine())?;

    // When: rust_burn captures the full resident state and delegates formula evaluation to the shared
    // Rust-family implementation.
    let snapshot = capture_diagnostic_snapshot(&state)?;
    let inspection = inspect(snapshot.inspection_request(state.configuration()))?;

    // Then: decoded moment evidence is observed and read-only capture leaves all live bytes alone.
    let moments = metric(&inspection, "per_weight_block:0:0", "moment_norms")?;
    assert_eq!(
        moments.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    assert_eq!(finite_bits(moments)?, [0_u64, 0_u64]);
    assert_eq!(before, dump_state(state.engine())?);
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        0
    );
    Ok(())
}

fn metric<'inspection>(
    inspection: &'inspection DiagnosticInspection,
    subject: &str,
    field_suffix: &str,
) -> Result<&'inspection kamerton_diagnostics::DiagnosticMetric, Box<dyn Error>> {
    kamerton_diagnostics::inspection_test_support::find_diagnostic_metric(
        inspection,
        subject,
        field_suffix,
        "required rust_burn diagnostic metric is absent",
    )
}

fn finite_bits(
    metric: &kamerton_diagnostics::DiagnosticMetric,
) -> Result<Vec<u64>, Box<dyn Error>> {
    kamerton_diagnostics::inspection_test_support::diagnostic_finite_bits(metric)
}

#[test]
fn should_capture_opt_in_forward_stores_without_changing_prediction_reverse_or_one_use_authority()
-> Result<(), Box<dyn Error>> {
    // Given: independent identical real ROCm owners, one ordinary and one opt-in diagnostic forward.
    let make = || {
        let configuration = training_configuration(OptimizerVariant::AdamW32)?;
        let engine = initialize_rocm_unregistered(
            &configuration,
            &crate::test_support::initialization_input(0x123)?,
            0,
        )?;
        crate::test_support::training_state(configuration, engine)
    };
    let mut ordinary = make()?;
    let mut selected = make()?;
    let shape = TensorShape::new(&[2, 2])?;
    let input = [0.25, -0.5, 0.5, -0.25];
    let reference = ordinary.forward(&shape, &input, "diagnostic-selected")?;
    let prediction =
        selected.forward_with_diagnostic_retention(&shape, &input, "diagnostic-selected")?;
    let before = dump_state(selected.engine())?;
    // When: the actual selected tape is read twice through the existing explicit diagnostic boundary.
    let first = capture_diagnostic_snapshot(&selected)?;
    let second = capture_diagnostic_snapshot(&selected)?;
    let inspection = inspect(first.inspection_request(selected.configuration()))?;
    // Then: observed forward stores are stable, absent reverse/loss sources honest, and authority unchanged.
    assert_eq!(prediction.output_values(), reference.output_values());
    assert_eq!(
        first.engine_snapshot_identity_sha256(),
        second.engine_snapshot_identity_sha256()
    );
    assert_eq!(
        metric(&inspection, "per_neuron:0:0", "activation_statistics")?.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    assert_eq!(
        metric(&inspection, "per_neuron:0:0", "gradient_statistics")?.disposition(),
        DiagnosticEvidenceDisposition::NoEvidence
    );
    assert_eq!(before, dump_state(selected.engine())?);
    assert_eq!(
        selected
            .activation_cache()
            .map(|cache| cache.batch_identity()),
        Some("diagnostic-selected")
    );
    assert_same_reverse(
        &mut ordinary,
        &mut selected,
        &reference,
        &prediction,
        &shape,
    )?;
    assert!(selected.activation_cache().is_none());
    let consumed = capture_diagnostic_snapshot(&selected)?;
    assert_eq!(
        metric(
            &inspect(consumed.inspection_request(selected.configuration()))?,
            "per_neuron:0:0",
            "activation_statistics"
        )?
        .disposition(),
        DiagnosticEvidenceDisposition::NoEvidence
    );
    Ok(())
}

fn assert_same_reverse(
    ordinary: &mut crate::runner::BurnTrainingState,
    selected: &mut crate::runner::BurnTrainingState,
    reference: &crate::engine::BurnGraphForwardResult,
    prediction: &crate::engine::BurnGraphForwardResult,
    shape: &TensorShape,
) -> Result<(), Box<dyn Error>> {
    let target = crate::engine::BurnGraphTarget::MeanSquaredError {
        shape,
        values: &[0.5; 4],
    };
    let bytes = br#"{"frozen_cohort_ordinals":[]}"#;
    let ordinals = kamerton_contracts::v1::decode_freeze_ordinals(bytes)
        .map_err(|_| "canonical freeze leaf")?;
    let freeze = crate::optimizer::OptimizerFreezeSelection::new(
        selected.configuration().model_configuration(),
        &ordinals,
        &kamerton_cryptography::sha256_hex(bytes),
    )?;
    let (reference_reverse, _) = ordinary.prepare_inspected_training_step(
        reference,
        &target,
        "diagnostic-selected",
        &freeze,
    )?;
    let (selected_reverse, _) = selected.prepare_inspected_training_step(
        prediction,
        &target,
        "diagnostic-selected",
        &freeze,
    )?;
    assert_eq!(
        reference_reverse.loss().to_bits(),
        selected_reverse.loss().to_bits()
    );
    assert_eq!(
        reference_reverse.input_gradient_values(),
        selected_reverse.input_gradient_values()
    );
    for (reference, selected) in reference_reverse
        .gradient_registry()
        .entries()
        .iter()
        .zip(selected_reverse.gradient_registry().entries())
    {
        assert_eq!(reference.canonical_name(), selected.canonical_name());
        assert_eq!(
            reference
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            selected
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}
