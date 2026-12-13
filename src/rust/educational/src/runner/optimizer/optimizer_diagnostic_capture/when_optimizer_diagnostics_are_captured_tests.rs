use std::error::Error;

use super::capture_optimizer_diagnostics;
use crate::configuration::{
    AdmittedConfiguration, ConfigurationRecord, OptimizerVariant, serialize_configuration,
};
use crate::diagnostics::{DiagnosticNumericSeries, ReadOnlyDiagnosticOptimizerSnapshot};
use crate::optimizer::{OptimizerMomentKind, decode_q8_moment_block};
use crate::runner::optimizer::native_optimizer_test_support::{self, SnapshotFixture};
use kamerton_cryptography::sha256_hex;

#[test]
fn should_capture_exact_actual_moments_products_and_authenticated_q8_codebook()
-> Result<(), Box<dyn Error>> {
    // Given: both native variants and actual wide state containing blockwise-q8 moments.
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        let fixture = wide_fixture(variant)?;
        // When: immutable diagnostics read the validated live owner without serialization.
        let snapshot = capture(&fixture)?;
        // Then: all decoded cells and cohort products match actual production state.
        assert_eq!(
            snapshot.configuration_sha256(),
            fixture.configuration.configuration_sha256()
        );
        assert_eq!(
            snapshot.parameter_generation_id(),
            fixture.engine.parameter_generation_id()
        );
        assert_eq!(snapshot.optimizer_variant_id(), variant.identifier());
        for (index, state) in fixture
            .optimizer
            .optimizer_state()
            .parameter_states()
            .iter()
            .enumerate()
        {
            let observed = snapshot.parameter_state(index).ok_or("missing parameter")?;
            let logical = logical_first_moment(state.first_moment())?;
            for (element, value) in logical.into_iter().enumerate() {
                assert_eq!(
                    captured_value(observed.first_moment(), element)?.to_bits(),
                    f64::from(value).to_bits()
                );
                assert_eq!(captured_value(observed.first_beta_product(), element)?, 1.0);
                assert_eq!(
                    captured_value(observed.second_beta_product(), element)?,
                    1.0
                );
            }
            assert_eq!(
                observed.uses_blockwise_q8(),
                state.first_moment().blockwise_q8_codes().is_some()
            );
        }
        let codebook = snapshot.first_moment_codebook().ok_or("missing codebook")?;
        assert_eq!(codebook.len(), 256);
        assert_eq!(captured_value(codebook, 127)?.to_bits(), 0.0_f64.to_bits());
        if variant == OptimizerVariant::HybridBlockwiseAdamW8Bit {
            assert!(
                fixture
                    .optimizer
                    .optimizer_state()
                    .parameter_states()
                    .iter()
                    .any(|state| state.first_moment().blockwise_q8_codes().is_some())
            );
        }
    }
    Ok(())
}

#[test]
fn should_keep_capture_immutable_and_bind_actual_successor_without_persistence()
-> Result<(), Box<dyn Error>> {
    // Given: a genuine initial optimizer snapshot and live owner.
    let mut fixture = native_optimizer_test_support::fixture(OptimizerVariant::AdamW32, false)?;
    let before = capture(&fixture)?;
    let identity = before.snapshot_identity_sha256().to_owned();
    let source_generation = before.parameter_generation_id().to_owned();
    // When: production applies an update and a fresh snapshot observes its successor.
    crate::optimizer::persistence_observation::take();
    native_optimizer_test_support::apply(&mut fixture, false)?;
    let after = capture(&fixture)?;
    // Then: prior immutable values stay unchanged and actual successor authority differs.
    assert_eq!(before.snapshot_identity_sha256(), identity);
    assert_eq!(before.parameter_generation_id(), source_generation);
    assert_ne!(after.snapshot_identity_sha256(), identity);
    assert_ne!(after.parameter_generation_id(), source_generation);
    assert_eq!(crate::optimizer::persistence_observation::take(), (0, 0));
    assert_eq!(
        before
            .parameter_state(0)
            .ok_or("source")?
            .first_beta_product()
            .values()
            .first()
            .copied()
            .ok_or("missing captured value")?,
        1.0
    );
    assert_eq!(
        after
            .parameter_state(0)
            .ok_or("successor")?
            .first_beta_product()
            .values()
            .first()
            .copied()
            .ok_or("missing captured value")?
            .to_bits(),
        f64::from(0.9_f32).to_bits()
    );
    Ok(())
}

#[test]
fn should_refuse_a_registry_from_a_different_live_generation() -> Result<(), Box<dyn Error>> {
    // Given: genuine source and successor owners.
    let mut fixture = native_optimizer_test_support::fixture(OptimizerVariant::AdamW32, false)?;
    let original = native_optimizer_test_support::fixture(OptimizerVariant::AdamW32, false)?;
    native_optimizer_test_support::apply(&mut fixture, false)?;
    // When: the successor optimizer is offered the superseded registry.
    // Then: no cross-generation snapshot can be constructed.
    assert!(
        capture_optimizer_diagnostics(
            &fixture.configuration,
            original.engine.parameter_registry(),
            &fixture.optimizer,
            &fixture.initialization_record
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn should_produce_real_combined_inspection_values_without_synthetic_snapshot_inputs()
-> Result<(), Box<dyn Error>> {
    // Given: genuine training owners and actual input/target values.
    let mut fixture = native_optimizer_test_support::fixture(OptimizerVariant::AdamW32, false)?;
    let input = native_optimizer_test_support::binary32(1.0)?;
    let target = native_optimizer_test_support::binary32(0.5)?;
    let workload = *fixture
        .configuration
        .workload_configuration()
        .ok_or("workload")?;
    // When: actual graph operations retain diagnostics and both owner adapters bind their values.
    let forward = crate::engine::forward(
        &mut fixture.engine,
        workload,
        &input.view()?,
        "diagnostics",
        crate::kernels::EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let backward = crate::engine::backward_with_diagnostic_retention(
        &mut fixture.engine,
        &forward,
        &crate::engine::GraphTarget::MeanSquaredError(target.view()?),
        "diagnostics",
    )?;
    let engine = crate::runner::capture_diagnostics(
        &fixture.configuration,
        &fixture.engine,
        &forward,
        Some(&backward),
    )?;
    let optimizer = capture(&fixture)?;
    let inspection =
        crate::diagnostics::inspect(crate::diagnostics::DiagnosticInspectionRequest::new(
            &fixture.configuration,
            &engine,
            Some(&optimizer),
        ))?;
    // Then: existing formulas consume actual gradients, activations and moments as observed evidence.
    for suffix in [
        ".gradient_statistics",
        ".activation_statistics",
        ".moment_norms",
    ] {
        let cells = inspection
            .metrics()
            .iter()
            .filter(|cell| cell.field().field_id().ends_with(suffix))
            .collect::<Vec<_>>();
        assert!(!cells.is_empty());
        assert!(cells.iter().all(|cell| cell.disposition()
            == crate::diagnostics::DiagnosticEvidenceDisposition::Observed));
    }
    assert!(fixture.engine.activation_cache().is_none());
    Ok(())
}

fn capture(
    fixture: &SnapshotFixture,
) -> Result<super::EducationalOptimizerDiagnosticSnapshot, crate::diagnostics::DiagnosticError> {
    capture_optimizer_diagnostics(
        &fixture.configuration,
        fixture.engine.parameter_registry(),
        &fixture.optimizer,
        &fixture.initialization_record,
    )
}

fn logical_first_moment(
    moment: &crate::optimizer::OptimizerMomentStorage,
) -> Result<Vec<f32>, Box<dyn Error>> {
    if let Some(values) = moment.binary32_values() {
        return Ok(values.to_vec());
    }
    let codes = moment.blockwise_q8_codes().ok_or("missing codes")?;
    let scales = moment.blockwise_q8_scales().ok_or("missing scales")?;
    let mut values = vec![0.0; codes.len()];
    for ((source, destination), scale) in codes.chunks(256).zip(values.chunks_mut(256)).zip(scales)
    {
        decode_q8_moment_block(OptimizerMomentKind::First, source, *scale, destination)?;
    }
    Ok(values)
}

fn wide_fixture(variant: OptimizerVariant) -> Result<SnapshotFixture, Box<dyn Error>> {
    let base = native_optimizer_test_support::configuration(variant, false, 0.01)?;
    let record = ConfigurationRecord::new(
        crate::test_support::model_configuration(64, 64, 64, 64, 1, true)?,
        base.optimizer_configuration().copied(),
        base.execution_configuration().clone(),
        None,
    );
    let bytes = serialize_configuration(&record)?;
    let configuration =
        AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &sha256_hex(&bytes))?;
    crate::runner::training::when_training_state_is_resumed_tests::fixture_with_configuration(
        0x123,
        configuration,
    )
}

fn captured_value(series: &DiagnosticNumericSeries, index: usize) -> Result<f64, Box<dyn Error>> {
    series
        .values()
        .get(index)
        .copied()
        .ok_or_else(|| "missing captured value".into())
}
