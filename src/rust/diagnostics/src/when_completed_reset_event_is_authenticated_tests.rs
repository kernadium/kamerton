//! Event, plan, ledger-advance, cohort-binding, and replay authentication tests.

use std::error::Error;

use super::completed_reset_test_support::{
    ACTION_IDENTITY, CompletedResetFixture, FixedMaterialReplay, FixtureOptimizer,
    assert_validation_rule, byte_payload, rebuild_event, replace_event, replace_ledger,
    valid_material, valid_q8, validate_snapshot,
};
use super::{
    CompletedResetEventSliceSnapshot, CompletedResetLedgerEntrySnapshot,
    CompletedResetLedgerSnapshot, CompletedResetValidationRule,
};

#[test]
fn should_refuse_plan_binding_when_policy_identity_is_missing() -> Result<(), Box<dyn Error>> {
    // Given: a reauthenticated event view that omits the plan's external policy identity.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let event = fixture.after.last_reset_event().ok_or("event")?;
    let mut fields = event.fields().clone();
    fields.policy_identity_sha256 = None;
    let forged = rebuild_event(fields, event.selected_slices(), b"missing-policy-event");
    let after = replace_event(&fixture.after, Some(forged));

    // When: event scalars are bound to the advisory plan.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: omission is not defaulted or accepted.
    assert_validation_rule(observed, CompletedResetValidationRule::EventPlanBinding);
    Ok(())
}

#[test]
fn should_refuse_generation_binding_when_event_generation_is_unchanged()
-> Result<(), Box<dyn Error>> {
    // Given: an event claiming identical pre- and post-parameter generations.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let event = fixture.after.last_reset_event().ok_or("event")?;
    let mut fields = event.fields().clone();
    fields.post_parameter_generation_id = fields.pre_parameter_generation_id.clone();
    let forged = rebuild_event(
        fields,
        event.selected_slices(),
        b"unchanged-generation-event",
    );
    let after = replace_event(&fixture.after, Some(forged));

    // When: generation binding runs before plan slice traversal.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: an unchanged reset generation cannot publish a receipt.
    assert_validation_rule(
        observed,
        CompletedResetValidationRule::EventGenerationBinding,
    );
    Ok(())
}

#[test]
fn should_refuse_slice_inventory_when_event_coordinate_differs_from_plan()
-> Result<(), Box<dyn Error>> {
    // Given: a valid-digest event slice naming an unplanned intermediate coordinate.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let event = fixture.after.last_reset_event().ok_or("event")?;
    let source = &event.selected_slices()[0];
    let slice = copy_slice(
        source,
        2,
        source.update_cohort_ordinal(),
        source.reset_generation(),
        source.up_projection_row_sha256(),
    );
    let forged = rebuild_event(event.fields().clone(), &[slice], b"wrong-coordinate-event");
    let after = replace_event(&fixture.after, Some(forged));

    // When: ordered event slices are compared positionally with the canonical plan.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: coordinate substitution refuses before ledger or material replay.
    assert_validation_rule(observed, CompletedResetValidationRule::EventSliceInventory);
    Ok(())
}

#[test]
fn should_refuse_slice_digest_when_event_material_identity_is_malformed()
-> Result<(), Box<dyn Error>> {
    // Given: a planned event slice with one non-SHA material identity.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let event = fixture.after.last_reset_event().ok_or("event")?;
    let source = &event.selected_slices()[0];
    let slice = copy_slice(
        source,
        source.intermediate_index(),
        source.update_cohort_ordinal(),
        source.reset_generation(),
        "not-a-digest",
    );
    let forged = rebuild_event(event.fields().clone(), &[slice], b"bad-slice-digest-event");
    let after = replace_event(&fixture.after, Some(forged));

    // When: event slice digests are authenticated before replay.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: malformed digest syntax reaches its exact typed rule.
    assert_validation_rule(observed, CompletedResetValidationRule::EventSliceDigest);
    Ok(())
}

#[test]
fn should_refuse_ledger_advance_when_selected_generation_skips_value() -> Result<(), Box<dyn Error>>
{
    // Given: a sorted post ledger advancing the selected fresh coordinate directly to two.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let entries = [CompletedResetLedgerEntrySnapshot::new(0, 1, 2)];
    let ledger = CompletedResetLedgerSnapshot::new(
        fixture.after.ledger().initialization_identity_sha256(),
        &entries,
        byte_payload(b"skipped-generation-ledger"),
    );
    let event = fixture.after.last_reset_event().ok_or("event")?;
    let mut fields = event.fields().clone();
    fields.post_ledger_sha256 = ledger.canonical_payload().sha256().to_owned();
    let rebound = rebuild_event(fields, event.selected_slices(), b"skipped-generation-event");
    let after = replace_event(&replace_ledger(&fixture.after, ledger), Some(rebound));

    // When: validation reconstructs the exact ledger advance from the pre-state.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: a skipped PRNG generation refuses atomically.
    assert_validation_rule(observed, CompletedResetValidationRule::LedgerAdvance);
    Ok(())
}

#[test]
fn should_refuse_cohort_binding_when_event_ordinal_is_forged() -> Result<(), Box<dyn Error>> {
    // Given: a planned slice whose reset generation is correct but cohort ordinal is adjacent.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;
    let event = fixture.after.last_reset_event().ok_or("event")?;
    let source = &event.selected_slices()[0];
    let slice = copy_slice(
        source,
        source.intermediate_index(),
        130,
        source.reset_generation(),
        source.up_projection_row_sha256(),
    );
    let forged = rebuild_event(event.fields().clone(), &[slice], b"wrong-cohort-event");
    let after = replace_event(&fixture.after, Some(forged));

    // When: OPT-AGE-001 derives the cohort ordinal from the exact graph coordinate.
    let observed = validate_snapshot(
        &fixture,
        &after,
        ACTION_IDENTITY,
        valid_material(&fixture),
        valid_q8(&fixture),
    );

    // Then: the adjacent ordinal cannot masquerade as the selected cohort.
    assert_validation_rule(observed, CompletedResetValidationRule::EventCohortBinding);
    Ok(())
}

#[test]
fn should_refuse_material_replay_when_dependency_returns_missing_result()
-> Result<(), Box<dyn Error>> {
    // Given: valid authenticated snapshots and a replay provider returning no material.
    let fixture = CompletedResetFixture::new(FixtureOptimizer::HybridQ8)?;

    // When: validation reaches independent PRNG-001 material replay.
    let observed = validate_snapshot(
        &fixture,
        &fixture.after,
        ACTION_IDENTITY,
        FixedMaterialReplay::missing(),
        valid_q8(&fixture),
    );

    // Then: absence is refused rather than treated as an empty selection.
    assert_validation_rule(observed, CompletedResetValidationRule::MaterialReplay);
    Ok(())
}

fn copy_slice(
    source: &CompletedResetEventSliceSnapshot,
    intermediate_index: u64,
    update_cohort_ordinal: u64,
    reset_generation: u32,
    up_digest: &str,
) -> CompletedResetEventSliceSnapshot {
    CompletedResetEventSliceSnapshot::new(
        source.block_number(),
        intermediate_index,
        update_cohort_ordinal,
        reset_generation,
        up_digest,
        source.gate_projection_row_sha256(),
        source.down_projection_column_sha256(),
    )
}
