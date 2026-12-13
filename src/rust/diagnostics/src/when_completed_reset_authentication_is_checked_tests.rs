//! Authentication, missing-field, order, and generation tests for completed-reset proof.

use std::error::Error;

use rstest::rstest;

use super::completed_reset_test_support::{
    ACTION_IDENTITY, CompletedResetFixture, FixedMaterialReplay, FixedQ8Replay,
    FixedSnapshotSource, FixtureOptimizer, assert_validation_rule, binary32_payload, byte_payload,
    replace_cohorts, replace_event, replace_ledger, replace_parameter, replace_state_fields,
    valid_material, valid_q8, validate_snapshot,
};
use super::{
    CompletedResetBinary32Payload, CompletedResetCohortSnapshot, CompletedResetLedgerEntrySnapshot,
    CompletedResetLedgerSnapshot, CompletedResetMomentSnapshot, CompletedResetParameterSnapshot,
    CompletedResetQ8Replay, CompletedResetSnapshotSource, CompletedResetValidation,
    CompletedResetValidationRequest, CompletedResetValidationRule, DiagnosticError,
    validate_completed_reset,
};

#[test]
fn should_emit_receipt_without_mutation_when_completed_reset_is_exact() -> Result<(), Box<dyn Error>>
{
    // Given: immutable hybrid-q8 pre/post snapshots and independent replay providers.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let expected_before = fixture.before.clone();
    let expected_after = fixture.after.clone();
    let before = FixedSnapshotSource::present(fixture.before.clone());
    let after = FixedSnapshotSource::present(fixture.after.clone());
    let material = FixedMaterialReplay::present(fixture.material.clone());
    let q8 = FixedQ8Replay::from_after(fixture.after.clone());

    // When: diagnostics validates every authenticated event and postcondition binding.
    let receipt = validate_completed_reset(CompletedResetValidationRequest {
        configuration: &fixture.configuration,
        initialization_record: &fixture.initialization_record,
        reset_plan: &fixture.plan,
        expected_action_identity_sha256: ACTION_IDENTITY,
        before: &before,
        after: &after,
        material_replay: &material,
        q8_replay: &q8,
    })?;

    // Then: a complete receipt is returned and all caller-owned evidence remains unchanged.
    assert_eq!(receipt.validated_selection_count(), 1);
    assert_eq!(
        receipt.pre_parameter_generation_id(),
        expected_before.fields().parameter_generation_id
    );
    assert_eq!(
        receipt.post_parameter_generation_id(),
        expected_after.fields().parameter_generation_id
    );
    assert_eq!(
        receipt.reset_event_sha256(),
        expected_after
            .last_reset_event()
            .ok_or("event")?
            .canonical_payload()
            .sha256()
    );
    assert_eq!(before.call_count(), 1);
    assert_eq!(after.call_count(), 1);
    assert_eq!(material.call_count(), 1);
    assert!(q8.call_count() > 0);
    assert_eq!(fixture.before, expected_before);
    assert_eq!(fixture.after, expected_after);
    Ok(())
}

#[test]
fn should_refuse_input_authentication_when_snapshot_source_returns_untyped_error()
-> Result<(), Box<dyn Error>> {
    // Given: a source dependency that returns an unrelated diagnostic refusal.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let before = FixedSnapshotSource::failing(DiagnosticError::InvalidNumericSeries);
    let after = FixedSnapshotSource::present(fixture.after.clone());
    let material = FixedMaterialReplay::present(fixture.material.clone());
    let q8 = FixedQ8Replay::from_after(fixture.after.clone());

    // When: validation crosses the authenticated snapshot-source boundary.
    let observed = run(&fixture, ACTION_IDENTITY, &before, &after, &material, &q8);

    // Then: the untyped dependency error is normalized to the stable input rule.
    assert_validation_rule(observed, CompletedResetValidationRule::InputAuthentication);
    Ok(())
}

#[test]
fn should_refuse_snapshot_authority_when_post_snapshot_is_missing() -> Result<(), Box<dyn Error>> {
    // Given: a valid pre-reset source and a post-reset source retaining no snapshot.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let before = FixedSnapshotSource::present(fixture.before.clone());
    let after = FixedSnapshotSource::missing();
    let material = FixedMaterialReplay::present(fixture.material.clone());
    let q8 = FixedQ8Replay::from_after(fixture.after.clone());

    // When: completed-reset validation requests both authenticated views.
    let observed = run(&fixture, ACTION_IDENTITY, &before, &after, &material, &q8);

    // Then: the missing post-state refuses before replay.
    assert_validation_rule(observed, CompletedResetValidationRule::SnapshotAuthority);
    assert_eq!(material.call_count(), 0);
    Ok(())
}

#[test]
fn should_refuse_generation_binding_when_completed_event_is_missing() -> Result<(), Box<dyn Error>>
{
    // Given: an otherwise valid post snapshot with no retained completed-reset event.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let after = replace_event(&fixture.after, None);

    // When: validation locates the event before semantic replay.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: the mandatory generation-binding event field refuses explicitly.
    assert_validation_rule(
        observed,
        CompletedResetValidationRule::EventGenerationBinding,
    );
    Ok(())
}

#[test]
fn should_refuse_snapshot_authority_when_optimizer_variant_is_forged() -> Result<(), Box<dyn Error>>
{
    // Given: a post snapshot whose top-level optimizer authority differs from configuration.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let mut fields = fixture.after.fields().clone();
    fields.optimizer_variant_id = "adamw32".to_owned();
    let after = replace_state_fields(&fixture.after, fields);

    // When: top-level snapshot authority is authenticated.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: variant forgery refuses before parameter traversal.
    assert_validation_rule(observed, CompletedResetValidationRule::SnapshotAuthority);
    Ok(())
}

#[test]
fn should_refuse_snapshot_inventory_when_parameter_name_is_forged() -> Result<(), Box<dyn Error>> {
    // Given: a graph-ordered parameter entry with a foreign canonical name.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let source = &fixture.after.parameters()[0];
    let replacement = CompletedResetParameterSnapshot::new(
        "foreign.weight",
        source.dimensions(),
        source.parameter().clone(),
        source.first_moment().clone(),
        source.second_moment().clone(),
    );
    let after = replace_parameter(&fixture.after, 0, replacement);

    // When: validation compares snapshot entries with the configuration-owned graph plan.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: inventory authentication rejects the renamed entry.
    assert_validation_rule(observed, CompletedResetValidationRule::SnapshotInventory);
    Ok(())
}

#[test]
fn should_refuse_snapshot_representation_when_moment_payload_is_missing()
-> Result<(), Box<dyn Error>> {
    // Given: a binary32 normalization moment with its required bit image removed.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let source = &fixture.after.parameters()[1];
    let replacement = CompletedResetParameterSnapshot::new(
        source.canonical_name(),
        source.dimensions(),
        source.parameter().clone(),
        CompletedResetMomentSnapshot::new("binary32", None, None, None),
        source.second_moment().clone(),
    );
    let after = replace_parameter(&fixture.after, 1, replacement);

    // When: representation fields are authenticated before postcondition checks.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: the missing representation member reaches its stable refusal rule.
    assert_validation_rule(
        observed,
        CompletedResetValidationRule::SnapshotRepresentation,
    );
    Ok(())
}

#[test]
fn should_refuse_snapshot_payload_when_parameter_digest_is_forged() -> Result<(), Box<dyn Error>> {
    // Given: an otherwise valid parameter bit image with a false declared digest.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let source = &fixture.after.parameters()[0];
    let payload = CompletedResetBinary32Payload::new(source.parameter().bits(), "0".repeat(64));
    let replacement = CompletedResetParameterSnapshot::new(
        source.canonical_name(),
        source.dimensions(),
        payload,
        source.first_moment().clone(),
        source.second_moment().clone(),
    );
    let after = replace_parameter(&fixture.after, 0, replacement);

    // When: exact little-endian payload authentication runs.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: digest forgery dominates all later numeric checks.
    assert_validation_rule(observed, CompletedResetValidationRule::SnapshotPayload);
    Ok(())
}

#[test]
fn should_refuse_finite_domain_when_parameter_contains_nan() -> Result<(), Box<dyn Error>> {
    // Given: a rehashed parameter payload containing one binary32 quiet NaN.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let source = &fixture.after.parameters()[0];
    let mut bits = source.parameter().bits().to_vec();
    bits[0] = f32::NAN.to_bits();
    let replacement = CompletedResetParameterSnapshot::new(
        source.canonical_name(),
        source.dimensions(),
        binary32_payload(&bits),
        source.first_moment().clone(),
        source.second_moment().clone(),
    );
    let after = replace_parameter(&fixture.after, 0, replacement);

    // When: numeric-domain authentication follows successful digest authentication.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: nonfinite snapshot state is refused before event replay.
    assert_validation_rule(observed, CompletedResetValidationRule::SnapshotFiniteDomain);
    Ok(())
}

#[test]
fn should_refuse_ledger_domain_when_entries_are_out_of_order() -> Result<(), Box<dyn Error>> {
    // Given: a rehashed post ledger whose valid coordinates are numerically reversed.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let entries = [
        CompletedResetLedgerEntrySnapshot::new(0, 2, 1),
        CompletedResetLedgerEntrySnapshot::new(0, 1, 1),
    ];
    let ledger = CompletedResetLedgerSnapshot::new(
        fixture.after.ledger().initialization_identity_sha256(),
        &entries,
        byte_payload(b"out-of-order-ledger"),
    );
    let after = replace_ledger(&fixture.after, ledger);

    // When: ledger admission checks strict block-intermediate ordering.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: ordering corruption refuses before generation advancement is considered.
    assert_validation_rule(observed, CompletedResetValidationRule::LedgerDomain);
    Ok(())
}

enum MomentRepresentationDefect {
    Q8MissingScales,
    Binary32WithCodes,
    WrongRepresentationIdentifier,
}

fn parameter_with_moment_defect(
    fixture: &CompletedResetFixture,
    defect: MomentRepresentationDefect,
) -> (usize, CompletedResetParameterSnapshot) {
    match defect {
        MomentRepresentationDefect::Q8MissingScales => {
            let source = &fixture.after.parameters()[0];
            let replacement = CompletedResetParameterSnapshot::new(
                source.canonical_name(),
                source.dimensions(),
                source.parameter().clone(),
                CompletedResetMomentSnapshot::new(
                    "blockwise_q8",
                    None,
                    source.first_moment().codes().cloned(),
                    None,
                ),
                source.second_moment().clone(),
            );
            (0, replacement)
        }
        MomentRepresentationDefect::Binary32WithCodes => {
            let source = &fixture.after.parameters()[1];
            let replacement = CompletedResetParameterSnapshot::new(
                source.canonical_name(),
                source.dimensions(),
                source.parameter().clone(),
                CompletedResetMomentSnapshot::new(
                    "binary32",
                    source.first_moment().binary32().cloned(),
                    Some(byte_payload(&[0_u8; 2])),
                    None,
                ),
                source.second_moment().clone(),
            );
            (1, replacement)
        }
        MomentRepresentationDefect::WrongRepresentationIdentifier => {
            let source = &fixture.after.parameters()[1];
            let replacement = CompletedResetParameterSnapshot::new(
                source.canonical_name(),
                source.dimensions(),
                source.parameter().clone(),
                CompletedResetMomentSnapshot::new("blockwise_q8", None, None, None),
                source.second_moment().clone(),
            );
            (1, replacement)
        }
    }
}

#[rstest]
#[case::q8_missing_scales(MomentRepresentationDefect::Q8MissingScales)]
#[case::binary32_with_codes(MomentRepresentationDefect::Binary32WithCodes)]
#[case::wrong_representation_identifier(MomentRepresentationDefect::WrongRepresentationIdentifier)]
fn should_refuse_snapshot_representation_when_binary32_or_q8_moment_storage_disagrees(
    #[case] defect: MomentRepresentationDefect,
) -> Result<(), Box<dyn Error>> {
    // Given: a parameter snapshot entry whose moment storage contradicts its expected representation.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let (parameter_index, replacement) = parameter_with_moment_defect(&fixture, defect);
    let corrupted_after = replace_parameter(&fixture.after, parameter_index, replacement);

    // When: snapshot representation authentication inspects the mismatched moment entry.
    let observed = validate_snapshot(
        &fixture,
        &corrupted_after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: the storage or representation contradiction fails with SnapshotRepresentation.
    assert_validation_rule(
        observed,
        CompletedResetValidationRule::SnapshotRepresentation,
    );
    Ok(())
}

#[test]
fn should_refuse_ledger_domain_when_initialization_digest_is_noncanonical()
-> Result<(), Box<dyn Error>> {
    // Given: a post snapshot ledger carrying a non-lowercase-hex initialization identity.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let ledger = CompletedResetLedgerSnapshot::new(
        "not-a-sha256-digest",
        fixture.after.ledger().entries(),
        byte_payload(b"malformed-initialization-digest"),
    );
    let after_ledger = replace_ledger(&fixture.after, ledger);

    // When: snapshot ledger admission inspects the corrupted post ledger.
    let observed = validate_snapshot(
        &fixture,
        &after_ledger,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: the noncanonical initialization digest refuses under LedgerDomain.
    assert_validation_rule(observed, CompletedResetValidationRule::LedgerDomain);
    Ok(())
}

#[test]
fn should_refuse_snapshot_finite_domain_when_cohort_beta_product_is_negative_zero()
-> Result<(), Box<dyn Error>> {
    // Given: a post snapshot whose first cohort beta product contains negative zero.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let mut negative_zero_beta = fixture.after.cohorts().first_beta_product().bits().to_vec();
    negative_zero_beta[0] = (-0.0_f32).to_bits();
    let after_cohorts = replace_cohorts(
        &fixture.after,
        CompletedResetCohortSnapshot::new(
            binary32_payload(&negative_zero_beta),
            fixture.after.cohorts().second_beta_product().clone(),
            fixture.after.cohorts().update_count(),
        ),
    );

    // When: cohort numeric-domain admission inspects the negative-zero beta product.
    let observed = validate_snapshot(
        &fixture,
        &after_cohorts,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: negative zero in cohort beta products refuses under SnapshotFiniteDomain.
    assert_validation_rule(observed, CompletedResetValidationRule::SnapshotFiniteDomain);
    Ok(())
}

fn run(
    fixture: &CompletedResetFixture,
    action_identity: &str,
    before: &dyn CompletedResetSnapshotSource,
    after: &dyn CompletedResetSnapshotSource,
    material: &FixedMaterialReplay,
    q8: &dyn CompletedResetQ8Replay,
) -> Result<CompletedResetValidation, DiagnosticError> {
    validate_completed_reset(CompletedResetValidationRequest {
        configuration: &fixture.configuration,
        initialization_record: &fixture.initialization_record,
        reset_plan: &fixture.plan,
        expected_action_identity_sha256: action_identity,
        before,
        after,
        material_replay: material,
        q8_replay: q8,
    })
}
