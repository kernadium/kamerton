//! Adversarial parameter, optimizer, q8, cohort, and replay postcondition tests.

use std::error::Error;

use rstest::rstest;

use super::completed_reset_test_support::{
    ACTION_IDENTITY, CompletedResetFixture, FixedQ8Replay, FixtureOptimizer,
    assert_validation_rule, binary32_payload, byte_payload, rebuild_event, replace_cohorts,
    replace_event, replace_parameter, valid_material, valid_q8, validate_snapshot,
};
use super::{
    CompletedResetCohortSnapshot, CompletedResetEventSliceSnapshot, CompletedResetMomentSnapshot,
    CompletedResetParameterSnapshot, CompletedResetValidationRule,
};

#[test]
fn should_validate_binary32_moments_when_adamw_reset_is_exact() -> Result<(), Box<dyn Error>> {
    // Given: an AdamW32 reset image with selected moment slices zeroed exactly.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::AdamW32)?;
    let q8 = valid_q8(&fixture);

    // When: completed-reset validation checks the complete binary32 optimizer image.
    let observed = validate_snapshot(
        &fixture,
        &fixture.after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        q8,
    )?;

    // Then: the receipt covers one selection and never invokes the q8 replay seam.
    assert_eq!(observed.validated_selection_count(), 1);
    Ok(())
}

#[test]
fn should_refuse_untouched_parameter_when_unselected_element_changes() -> Result<(), Box<dyn Error>>
{
    // Given: a rehashed unselected input-projection element changed after reset.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let source = &fixture.after.parameters()[0];
    let mut bits = source.parameter().bits().to_vec();
    bits[0] = 0.5_f32.to_bits();
    let replacement = parameter_with_payload(source, &bits);
    let after = replace_parameter(&fixture.after, 0, replacement);

    // When: parameter postconditions compare every element outside selected slices.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: a peer parameter cannot move during the reset transaction.
    assert_validation_rule(observed, CompletedResetValidationRule::UntouchedParameter);
    Ok(())
}

#[test]
fn should_refuse_selected_material_when_reset_row_differs_from_replay() -> Result<(), Box<dyn Error>>
{
    // Given: a rehashed selected up-projection row differing by one finite bit image.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let source = &fixture.after.parameters()[2];
    let mut bits = source.parameter().bits().to_vec();
    bits[64] = 1.5_f32.to_bits();
    let replacement = parameter_with_payload(source, &bits);
    let after = replace_parameter(&fixture.after, 2, replacement);

    // When: selected slices are compared with independently replayed PRNG material.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: self-authenticated snapshot bytes cannot substitute for deterministic material.
    assert_validation_rule(
        observed,
        CompletedResetValidationRule::SelectedParameterMaterial,
    );
    Ok(())
}

#[rstest]
#[case::selected_value_is_not_positive_zero(2, 64, 0.5_f32.to_bits())]
#[case::unselected_value_changes(0, 0, 0.75_f32.to_bits())]
fn should_refuse_binary32_moment_when_exact_image_differs(
    #[case] parameter_index: usize,
    #[case] element_index: usize,
    #[case] replacement_bits: u32,
) -> Result<(), Box<dyn Error>> {
    // Given: an AdamW32 moment with one selected or untouched value changed and rehashed.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::AdamW32)?;
    let source = &fixture.after.parameters()[parameter_index];
    let mut bits = source
        .first_moment()
        .binary32()
        .ok_or("binary moment")?
        .bits()
        .to_vec();
    bits[element_index] = replacement_bits;
    let replacement = parameter_with_first_moment(source, binary32_moment(&bits));
    let after = replace_parameter(&fixture.after, parameter_index, replacement);

    // When: exact binary32 optimizer postconditions visit the complete moment image.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: neither selected nor untouched moment values may differ from their exact image.
    assert_validation_rule(observed, CompletedResetValidationRule::Binary32MomentImage);
    Ok(())
}

#[test]
fn should_refuse_q8_image_when_reencoded_code_differs_from_replay() -> Result<(), Box<dyn Error>> {
    // Given: a selected hybrid-q8 first-moment code changed behind a valid payload digest.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let source = &fixture.after.parameters()[2];
    let moment = source.first_moment();
    let mut codes = moment.codes().ok_or("q8 codes")?.bytes().to_vec();
    codes[0] ^= 1;
    let forged = CompletedResetMomentSnapshot::new(
        "blockwise_q8",
        None,
        Some(byte_payload(&codes)),
        moment.scales().cloned(),
    );
    let replacement = parameter_with_first_moment(source, forged);
    let after = replace_parameter(&fixture.after, 2, replacement);

    // When: independent q8 replay produces the original complete post-reset block image.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: even one rehashed code mismatch refuses the transaction proof.
    assert_validation_rule(observed, CompletedResetValidationRule::Q8MomentImage);
    Ok(())
}

#[test]
fn should_refuse_q8_replay_when_provider_returns_no_image() -> Result<(), Box<dyn Error>> {
    // Given: valid hybrid-q8 snapshots and a replay provider returning no expected image.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;

    // When: optimizer postconditions request exact whole-block re-encoding evidence.
    let observed = validate_snapshot(
        &fixture,
        &fixture.after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        FixedQ8Replay::missing(),
    );

    // Then: missing replay evidence is not inferred from the post snapshot.
    assert_validation_rule(observed, CompletedResetValidationRule::Q8MomentReplay);
    Ok(())
}

#[test]
fn should_refuse_q8_replay_when_provider_returns_binary32_representation()
-> Result<(), Box<dyn Error>> {
    // Given: a q8 transaction and a replay provider returning the wrong representation.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let wrong = binary32_moment(&[0.0_f32.to_bits()]);

    // When: replay schema is authenticated before comparison with post-state bytes.
    let observed = validate_snapshot(
        &fixture,
        &fixture.after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        FixedQ8Replay::fixed(wrong),
    );

    // Then: representation substitution reaches the q8 replay rule.
    assert_validation_rule(observed, CompletedResetValidationRule::Q8MomentReplay);
    Ok(())
}

#[rstest]
#[case::selected_product_is_not_one(129, 0.5_f32.to_bits())]
#[case::unselected_product_changes(0, 0.25_f32.to_bits())]
fn should_refuse_cohort_values_when_exact_product_differs(
    #[case] cohort_index: usize,
    #[case] replacement_bits: u32,
) -> Result<(), Box<dyn Error>> {
    // Given: a selected or untouched cohort product changed and was rehashed.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let cohorts = mutated_cohorts(&fixture, cohort_index, replacement_bits, 7);
    let after = replace_cohorts(&fixture.after, cohorts);

    // When: OPT-AGE-001 cohort postconditions compare selected and untouched products exactly.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: selected products reset to one while untouched products remain bit-identical.
    assert_validation_rule(observed, CompletedResetValidationRule::CohortValues);
    Ok(())
}

#[test]
fn should_refuse_cohort_inventory_when_reset_changes_update_count() -> Result<(), Box<dyn Error>> {
    // Given: otherwise exact cohort images with the root optimizer receipt incremented.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let cohorts = mutated_cohorts(&fixture, 129, 1.0_f32.to_bits(), 8);
    let after = replace_cohorts(&fixture.after, cohorts);

    // When: reset validation separates optimizer applies from reset transactions.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: reset may not increment the independent update receipt.
    assert_validation_rule(observed, CompletedResetValidationRule::CohortInventory);
    Ok(())
}

#[test]
fn should_refuse_action_identity_when_expected_identity_is_not_authenticated()
-> Result<(), Box<dyn Error>> {
    // Given: exact completed-reset evidence but an unauthenticated expected action identity.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;

    // When: validation authenticates the trust anchor before comparing event fields.
    let observed = validate_snapshot(
        &fixture,
        &fixture.after,
        "not-a-digest",
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: an invalid trust anchor reaches the action-identity rule.
    assert_validation_rule(observed, CompletedResetValidationRule::EventActionIdentity);
    Ok(())
}

#[test]
fn should_refuse_self_consistent_forgery_when_event_and_post_image_differ_from_replay()
-> Result<(), Box<dyn Error>> {
    // Given: a selected row and matching event digest forged together after a real reset.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let source = &fixture.after.parameters()[2];
    let mut bits = source.parameter().bits().to_vec();
    bits[64] = 1.5_f32.to_bits();
    let parameter = parameter_with_payload(source, &bits);
    let selected_row = binary32_payload(&bits[64..128]);
    let event = fixture.after.last_reset_event().ok_or("event")?;
    let event_slice = &event.selected_slices()[0];
    let forged_slice = CompletedResetEventSliceSnapshot::new(
        event_slice.block_number(),
        event_slice.intermediate_index(),
        event_slice.update_cohort_ordinal(),
        event_slice.reset_generation(),
        selected_row.sha256(),
        event_slice.gate_projection_row_sha256(),
        event_slice.down_projection_column_sha256(),
    );
    let forged_event = rebuild_event(
        event.fields().clone(),
        &[forged_slice],
        b"self-consistent-forgery",
    );
    let after = replace_event(
        &replace_parameter(&fixture.after, 2, parameter),
        Some(forged_event),
    );

    // When: independent material replay is compared with both forged event and snapshot.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: agreement between two forged leaves cannot replace independent PRNG replay.
    assert_validation_rule(observed, CompletedResetValidationRule::MaterialReplay);
    Ok(())
}

fn parameter_with_payload(
    source: &CompletedResetParameterSnapshot,
    bits: &[u32],
) -> CompletedResetParameterSnapshot {
    CompletedResetParameterSnapshot::new(
        source.canonical_name(),
        source.dimensions(),
        binary32_payload(bits),
        source.first_moment().clone(),
        source.second_moment().clone(),
    )
}

fn parameter_with_first_moment(
    source: &CompletedResetParameterSnapshot,
    first_moment: CompletedResetMomentSnapshot,
) -> CompletedResetParameterSnapshot {
    CompletedResetParameterSnapshot::new(
        source.canonical_name(),
        source.dimensions(),
        source.parameter().clone(),
        first_moment,
        source.second_moment().clone(),
    )
}

fn binary32_moment(bits: &[u32]) -> CompletedResetMomentSnapshot {
    CompletedResetMomentSnapshot::new("binary32", Some(binary32_payload(bits)), None, None)
}

fn mutated_cohorts(
    fixture: &CompletedResetFixture,
    index: usize,
    value: u32,
    update_count: u64,
) -> CompletedResetCohortSnapshot {
    let mut first = fixture.after.cohorts().first_beta_product().bits().to_vec();
    let mut second = fixture
        .after
        .cohorts()
        .second_beta_product()
        .bits()
        .to_vec();
    first[index] = value;
    second[index] = value;
    CompletedResetCohortSnapshot::new(
        binary32_payload(&first),
        binary32_payload(&second),
        update_count,
    )
}
