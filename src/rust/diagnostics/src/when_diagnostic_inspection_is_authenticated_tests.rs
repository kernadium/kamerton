//! Refusal-order and immutable-snapshot tests for diagnostic inspection.

use std::error::Error;

use super::diagnostic_test_support::{CompleteEngineSnapshot, CompleteOptimizerSnapshot};
use super::test_support::TRAINING;
use super::{
    DiagnosticError, DiagnosticInspectionRequest, DiagnosticNumericMatrix, DiagnosticNumericSeries,
    inspect,
};

#[test]
fn should_match_the_current_golden_when_diagnostic_training_configuration_is_copied()
-> Result<(), Box<dyn Error>> {
    // Given: the diagnostic shape fixture and current AdamW32 MSE configuration role.
    let repository = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let expected = kamerton_runner_support::read_current_golden_artifact(
        &repository,
        "2a",
        "fp32",
        "configuration",
    )?;
    // When: ordinary tests compare the actual copied bytes against that independent artifact.
    // Then: changes cannot silently diverge; there is no static expected hash to refresh.
    assert_eq!(TRAINING, expected);
    Ok(())
}

#[test]
fn should_refuse_identity_first_when_engine_snapshot_identity_is_not_lowercase_sha256()
-> Result<(), Box<dyn Error>> {
    // Given: otherwise coherent snapshots whose engine-state identity is malformed.
    let configuration = super::diagnostic_test_support::configuration()?;
    let mut engine_snapshot = CompleteEngineSnapshot::new(&configuration)?;
    let optimizer_snapshot = CompleteOptimizerSnapshot::new(&configuration)?;
    engine_snapshot.snapshot_identity = "not-a-digest".to_owned();

    // When: inspection authenticates identities before snapshot bindings and formulas.
    let observed = inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &engine_snapshot,
        Some(&optimizer_snapshot),
    ));

    // Then: the typed identity refusal wins without evaluating numeric evidence.
    assert_eq!(
        observed,
        Err(DiagnosticError::InvalidIdentity("engine snapshot"))
    );
    Ok(())
}

#[test]
fn should_refuse_configuration_when_engine_snapshot_belongs_to_another_configuration()
-> Result<(), Box<dyn Error>> {
    // Given: a valid snapshot identity paired with a different configuration identity.
    let configuration = super::diagnostic_test_support::configuration()?;
    let mut engine_snapshot = CompleteEngineSnapshot::new(&configuration)?;
    engine_snapshot.configuration_sha256 =
        "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd".to_owned();

    // When: inspection authenticates the engine-to-configuration binding.
    let observed = inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &engine_snapshot,
        None,
    ));

    // Then: a typed mismatch prevents any formula from seeing the foreign snapshot.
    assert_eq!(observed, Err(DiagnosticError::EngineConfigurationMismatch));
    Ok(())
}

#[test]
fn should_refuse_binding_when_engine_and_optimizer_generations_differ() -> Result<(), Box<dyn Error>>
{
    // Given: individually valid snapshots from two different parameter generations.
    let configuration = super::diagnostic_test_support::configuration()?;
    let engine_snapshot = CompleteEngineSnapshot::new(&configuration)?;
    let mut optimizer_snapshot = CompleteOptimizerSnapshot::new(&configuration)?;
    optimizer_snapshot.generation_identity =
        "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd".to_owned();

    // When: inspection authenticates their common-generation claim before formulas.
    let observed = inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &engine_snapshot,
        Some(&optimizer_snapshot),
    ));

    // Then: mixed generations cannot be published as one diagnostic observation.
    assert_eq!(observed, Err(DiagnosticError::SnapshotBindingMismatch));
    Ok(())
}

#[test]
fn should_capture_private_immutable_values_when_snapshot_inputs_are_mutated_after_construction()
-> Result<(), Box<dyn Error>> {
    // Given: caller-owned series and matrix storage captured by diagnostic snapshot values.
    let mut series_source = vec![1.0, 2.0];
    let mut matrix_source = vec![3.0, 4.0, 5.0, 6.0];
    let series = DiagnosticNumericSeries::new(&series_source)?;
    let matrix = DiagnosticNumericMatrix::new(2, 2, &matrix_source)?;

    // When: the caller mutates every source allocation after construction.
    series_source.fill(9.0);
    matrix_source.fill(9.0);

    // Then: diagnostics exposes only its private immutable captured values.
    assert_eq!(series.values(), &[1.0, 2.0]);
    assert_eq!(matrix.values().values(), &[3.0, 4.0, 5.0, 6.0]);
    Ok(())
}

#[test]
fn should_reproduce_content_identity_when_equal_snapshots_are_inspected_twice()
-> Result<(), Box<dyn Error>> {
    // Given: two independently allocated but value-equal engine and optimizer snapshots.
    let configuration = super::diagnostic_test_support::configuration()?;
    let first_engine = CompleteEngineSnapshot::new(&configuration)?;
    let first_optimizer = CompleteOptimizerSnapshot::new(&configuration)?;
    let second_engine = CompleteEngineSnapshot::new(&configuration)?;
    let second_optimizer = CompleteOptimizerSnapshot::new(&configuration)?;

    // When: each pair is inspected independently through read-only ports.
    let first = inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &first_engine,
        Some(&first_optimizer),
    ))?;
    let second = inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &second_engine,
        Some(&second_optimizer),
    ))?;

    // Then: exact registry order and raw bits yield one stable content identity.
    assert_eq!(
        first.inspection_identity_sha256(),
        second.inspection_identity_sha256()
    );
    assert_eq!(first, second);
    Ok(())
}
