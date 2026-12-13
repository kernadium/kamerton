//! Unit tests for shared diagnostic snapshot identity hashing and captured optimizer carrier.

use std::error::Error;

use rstest::rstest;

use super::{
    CapturedDiagnosticOptimizerSnapshot, DiagnosticNumericMatrix, DiagnosticNumericSeries,
    DiagnosticOptimizerIdentity, DiagnosticOptimizerParameterSnapshot, DiagnosticSnapshotIdentity,
    MATRIX_VALUES_SERIES_IDENTITY, ReadOnlyDiagnosticOptimizerSnapshot,
};

const PINNED_RAW_MATRIX_DIGEST: &str =
    "095b5cb2efaf0727039302fd3f46c2f82a945f0a34785df2e58180193636803b";
const PINNED_SERIES_MATRIX_DIGEST: &str =
    "87e7c18830ec98a2645ee258b3776c1a4e8d33bb7de4eb03763d66aafc49b22f";

fn identity_digest_with_raw_matrix(
    role: &str,
    extra_text: &str,
    series_values: &[f64],
    row_count: usize,
    column_count: usize,
    matrix_values: &[f64],
) -> Result<String, Box<dyn Error>> {
    let series = DiagnosticNumericSeries::new(series_values)?;
    let matrix = DiagnosticNumericMatrix::new(row_count, column_count, matrix_values)?;
    let mut builder = DiagnosticSnapshotIdentity::new(role, "config", "generation");
    builder.append_text(extra_text);
    builder.append_series("series", &series);
    builder.append_matrix("matrix", None, &matrix);
    Ok(builder.finish())
}

fn sample_parameter_state(
    uses_blockwise_q8: bool,
) -> Result<DiagnosticOptimizerParameterSnapshot, Box<dyn Error>> {
    Ok(DiagnosticOptimizerParameterSnapshot::new(
        DiagnosticNumericSeries::new(&[-0.5, 0.25])?,
        DiagnosticNumericSeries::new(&[0.5, 0.25])?,
        DiagnosticNumericSeries::new(&[0.9, 0.81])?,
        DiagnosticNumericSeries::new(&[0.99, 0.9801])?,
        uses_blockwise_q8,
    )?)
}

fn capture_optimizer_snapshot(
    update_count: Option<u64>,
    first_moment_codebook: Option<DiagnosticNumericSeries>,
    parameter_states: Box<[DiagnosticOptimizerParameterSnapshot]>,
) -> Result<CapturedDiagnosticOptimizerSnapshot, Box<dyn Error>> {
    Ok(CapturedDiagnosticOptimizerSnapshot::new(
        DiagnosticOptimizerIdentity {
            role: "kamerton.test-optimizer-snapshot/v1",
            configuration_sha256: "configuration-digest",
            parameter_generation_id: "generation-digest",
            optimizer_variant_id: "hybrid_blockwise_adamw8bit",
        },
        update_count,
        first_moment_codebook,
        parameter_states,
    )?)
}

fn capture_matrix_digest(series_identity: Option<&str>) -> Result<String, Box<dyn Error>> {
    let series = DiagnosticNumericSeries::new(&[1.0, -2.5])?;
    let matrix = DiagnosticNumericMatrix::new(2, 1, &[1.0, -2.5])?;
    let mut builder = DiagnosticSnapshotIdentity::new("role-a", "config", "generation");
    builder.append_text("extra");
    builder.append_series("series", &series);
    builder.append_matrix("matrix", series_identity, &matrix);
    Ok(builder.finish())
}

#[test]
fn should_match_pinned_sha256_when_matrix_uses_raw_value_framing() -> Result<(), Box<dyn Error>> {
    // Given: canonical role, text, numeric series, and row-major matrix inputs.
    // When: computing the snapshot digest with raw matrix-value framing (None).
    let observed_digest = capture_matrix_digest(None)?;
    // Then: the observed SHA-256 matches the pinned little-endian binary64 raw framing digest.
    assert_eq!(observed_digest, PINNED_RAW_MATRIX_DIGEST);
    assert_ne!(observed_digest, PINNED_SERIES_MATRIX_DIGEST);
    Ok(())
}

#[test]
fn should_match_pinned_sha256_when_matrix_uses_named_series_framing() -> Result<(), Box<dyn Error>>
{
    // Given: identical series and matrix inputs encoded with the named element-series framing.
    // When: hashing the matrix with an explicit element-series identity.
    let observed_digest = capture_matrix_digest(Some(MATRIX_VALUES_SERIES_IDENTITY))?;
    // Then: the digest matches the pinned named-series digest and stays distinct from raw framing.
    assert_eq!(observed_digest, PINNED_SERIES_MATRIX_DIGEST);
    assert_ne!(observed_digest, PINNED_RAW_MATRIX_DIGEST);
    Ok(())
}

#[rstest]
#[case::role("role-b", "extra", &[1.0, -2.5], 2, 1, &[1.0, -2.5])]
#[case::text("role-a", "other", &[1.0, -2.5], 2, 1, &[1.0, -2.5])]
#[case::series("role-a", "extra", &[1.0, -2.25], 2, 1, &[1.0, -2.5])]
#[case::matrix_shape("role-a", "extra", &[1.0, -2.5], 1, 2, &[1.0, -2.5])]
#[case::matrix_values("role-a", "extra", &[1.0, -2.5], 2, 1, &[1.0, -2.25])]
fn should_alter_identity_digest_when_one_domain_input_differs(
    #[case] role: &str,
    #[case] extra_text: &str,
    #[case] series_values: &[f64],
    #[case] row_count: usize,
    #[case] column_count: usize,
    #[case] matrix_values: &[f64],
) -> Result<(), Box<dyn Error>> {
    // Given: baseline inputs pinning the domain-separated identity digest.
    let baseline_digest = PINNED_RAW_MATRIX_DIGEST;
    // When: exactly one role, text, series, or matrix property varies from the baseline.
    let candidate_digest = identity_digest_with_raw_matrix(
        role,
        extra_text,
        series_values,
        row_count,
        column_count,
        matrix_values,
    )?;
    // Then: the resulting SHA-256 identity differs from the baseline digest.
    assert_eq!(candidate_digest.len(), 64);
    assert_ne!(candidate_digest, baseline_digest);
    Ok(())
}

#[test]
fn should_retain_identity_metadata_when_optimizer_snapshot_is_captured()
-> Result<(), Box<dyn Error>> {
    // Given: validated baseline optimizer parameter snapshot inputs.
    let state = sample_parameter_state(true)?;
    // When: capturing an immutable optimizer snapshot carrier.
    let captured = capture_optimizer_snapshot(None, None, vec![state].into_boxed_slice())?;
    // Then: all immutable configuration, variant, generation, and SHA-256 metadata fields remain.
    assert_eq!(captured.configuration_sha256(), "configuration-digest");
    assert_eq!(
        captured.optimizer_variant_id(),
        "hybrid_blockwise_adamw8bit"
    );
    assert_eq!(captured.parameter_generation_id(), "generation-digest");
    assert_eq!(captured.snapshot_identity_sha256().len(), 64);
    Ok(())
}

#[test]
fn should_retain_codebook_when_supplied_to_optimizer_snapshot() -> Result<(), Box<dyn Error>> {
    // Given: a validated first-moment q8 codebook and parameter state.
    let codebook = DiagnosticNumericSeries::new(&[-1.0, 0.0, 1.0])?;
    let state = sample_parameter_state(true)?;
    // When: capturing an optimizer snapshot carrying that codebook.
    let captured =
        capture_optimizer_snapshot(None, Some(codebook.clone()), vec![state].into_boxed_slice())?;
    // Then: the trait exposes the exact supplied first-moment codebook.
    assert_eq!(captured.first_moment_codebook(), Some(&codebook));
    Ok(())
}

#[test]
fn should_omit_codebook_when_none_is_supplied_to_optimizer_snapshot() -> Result<(), Box<dyn Error>>
{
    // Given: a parameter state captured without a q8 first-moment codebook.
    let state = sample_parameter_state(false)?;
    // When: capturing an optimizer snapshot with `None` codebook.
    let captured = capture_optimizer_snapshot(None, None, vec![state].into_boxed_slice())?;
    // Then: the trait exposes `None` for the first-moment codebook.
    assert!(captured.first_moment_codebook().is_none());
    Ok(())
}

#[test]
fn should_return_parameter_state_only_within_bounds_when_indexed() -> Result<(), Box<dyn Error>> {
    // Given: an optimizer snapshot holding one parameter state entry.
    let state = sample_parameter_state(false)?;
    let captured = capture_optimizer_snapshot(None, None, vec![state].into_boxed_slice())?;
    // When: querying valid index zero and out-of-range index one.
    let first_entry = captured.parameter_state(0);
    let past_end_entry = captured.parameter_state(1);
    // Then: only the in-bounds parameter state is returned.
    assert!(first_entry.is_some());
    assert!(past_end_entry.is_none());
    Ok(())
}

#[test]
fn should_change_digest_when_only_update_count_differs() -> Result<(), Box<dyn Error>> {
    // Given: identical codebook and parameter states differing only in update count presence.
    let codebook = DiagnosticNumericSeries::new(&[-1.0, 0.0, 1.0])?;
    let state = sample_parameter_state(true)?;
    // When: capturing with no update count versus an explicit update count of three.
    let baseline = capture_optimizer_snapshot(
        None,
        Some(codebook.clone()),
        vec![state.clone()].into_boxed_slice(),
    )?;
    let candidate =
        capture_optimizer_snapshot(Some(3), Some(codebook), vec![state].into_boxed_slice())?;
    // Then: update count participation changes the snapshot identity digest.
    assert_ne!(
        baseline.snapshot_identity_sha256(),
        candidate.snapshot_identity_sha256()
    );
    Ok(())
}

#[test]
fn should_change_digest_when_only_codebook_differs() -> Result<(), Box<dyn Error>> {
    // Given: identical update count and parameter states differing only in codebook presence.
    let codebook = DiagnosticNumericSeries::new(&[-1.0, 0.0, 1.0])?;
    let state = sample_parameter_state(true)?;
    // When: capturing without a codebook versus with a supplied codebook.
    let baseline =
        capture_optimizer_snapshot(Some(3), None, vec![state.clone()].into_boxed_slice())?;
    let candidate =
        capture_optimizer_snapshot(Some(3), Some(codebook), vec![state].into_boxed_slice())?;
    // Then: codebook presence alters the snapshot identity digest.
    assert_ne!(
        baseline.snapshot_identity_sha256(),
        candidate.snapshot_identity_sha256()
    );
    Ok(())
}

#[test]
fn should_change_digest_when_only_blockwise_q8_flag_differs() -> Result<(), Box<dyn Error>> {
    // Given: identical series values differing solely in whether blockwise q8 is enabled.
    let binary32_state = sample_parameter_state(false)?;
    let q8_state = sample_parameter_state(true)?;
    // When: capturing two optimizer snapshots under otherwise identical metadata.
    let baseline = capture_optimizer_snapshot(None, None, vec![binary32_state].into_boxed_slice())?;
    let candidate = capture_optimizer_snapshot(None, None, vec![q8_state].into_boxed_slice())?;
    // Then: the parameter representation tag changes the snapshot identity digest.
    assert_ne!(
        baseline.snapshot_identity_sha256(),
        candidate.snapshot_identity_sha256()
    );
    Ok(())
}

#[test]
fn should_change_digest_when_only_parameter_states_become_empty() -> Result<(), Box<dyn Error>> {
    // Given: identical metadata with one parameter state versus zero parameter states.
    let state = sample_parameter_state(false)?;
    // When: capturing populated versus empty parameter state slices.
    let baseline = capture_optimizer_snapshot(None, None, vec![state].into_boxed_slice())?;
    let candidate = capture_optimizer_snapshot(None, None, Box::new([]))?;
    // Then: parameter state entries participate in the snapshot identity digest.
    assert_ne!(
        baseline.snapshot_identity_sha256(),
        candidate.snapshot_identity_sha256()
    );
    Ok(())
}
