//! Last-event admission joins history, not a new reset execution or later parameter generation.

use super::reset_event_test_support::{fixture, foreign_generation_event, with_modified_event};
use super::{
    NeuronResetGenerationEntry, NeuronResetGenerationLedger, OptimizerResetError, PayloadIdentity,
    authenticate_reset_history,
};
use crate::configuration::OptimizerVariant;
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::adamw(OptimizerVariant::AdamW32, false)]
#[case::hybrid(OptimizerVariant::HybridBlockwiseAdamW8Bit, false)]
#[case::foreign_generation(OptimizerVariant::AdamW32, true)]
fn should_join_saved_reset_history_when_complete_lineage_and_ledger_authenticate(
    #[case] variant: OptimizerVariant,
    #[case] foreign: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: complete real native reset state and its event, including an opaque foreign-generation control.
    let fixture = fixture(variant)?;
    let ledger = fixture
        .candidate
        .state_and_ledger()
        .neuron_reset_generation_ledger();
    let (event, bytes, identity) = foreign_generation_event(fixture.candidate.event(), foreign)?;
    // When: incoming history is joined without a current-parameter generation input or writer callback.
    let actual = authenticate_reset_history(
        &fixture.reset.plan,
        variant,
        &fixture.reset.initialization_record,
        ledger,
        Some((&bytes, &identity)),
    )?;
    // Then: exact saved generation/bytes survive and no ledger coordinate or reset count changes.
    assert_eq!(actual, Some(event));
    assert_eq!(
        super::neuron_reset_ledger_codec::encode_ledger(&fixture.reset.plan, ledger)?,
        fixture.candidate.generation_ledger_payload()
    );
    assert_eq!(
        fixture
            .candidate
            .state_and_ledger()
            .optimizer_state()
            .cohort_ages()
            .update_count(),
        73
    );
    Ok(())
}

#[rstest]
#[case::empty_absent(true, false, true)]
#[case::empty_present(true, true, false)]
#[case::nonempty_absent(false, false, false)]
fn should_enforce_exact_history_presence_when_authenticated_ledger_is_empty_or_nonempty(
    #[case] empty: bool,
    #[case] present: bool,
    #[case] success: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: one authenticated initialization and explicit empty/nonempty native ledger.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let root = NeuronResetGenerationLedger::root(&fixture.reset.initialization_record.sha256()?)?;
    let ledger = if empty {
        &root
    } else {
        fixture
            .candidate
            .state_and_ledger()
            .neuron_reset_generation_ledger()
    };
    let bytes = fixture.candidate.event_payload();
    let identity = PayloadIdentity::from_bytes(bytes)?;
    // When: event presence is checked against the actual ledger, never inferred from update_count.
    let actual = authenticate_reset_history(
        &fixture.reset.plan,
        OptimizerVariant::AdamW32,
        &fixture.reset.initialization_record,
        ledger,
        present.then_some((bytes, &identity)),
    );
    // Then: only the empty/absent root is accepted; other presence defects remain explicit.
    if success {
        assert_eq!(actual?, None);
    } else {
        assert_eq!(
            actual.err(),
            Some(OptimizerResetError::InvalidAuthority(
                "last reset event presence"
            ))
        );
    }
    Ok(())
}

#[rstest]
#[case::seed("seed")]
#[case::initialization("initialization")]
#[case::post_ledger("post_ledger")]
#[case::variant("variant")]
fn should_refuse_saved_history_when_an_authenticated_event_lineage_field_differs(
    #[case] defect: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: exact canonical event bytes with one semantically valid but unrelated lineage field.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let repeated_hex_digest = "f".repeat(64);
    let event =
        with_modified_event(
            fixture.candidate.event(),
            |values, selected_variant| match defect {
                "seed" => values.parameter_seed = "0x0000000000000456",
                "initialization" => {
                    values.initialization_event_identity_sha256 = &repeated_hex_digest;
                }
                "post_ledger" => values.post_generation_ledger_sha256 = &repeated_hex_digest,
                _ => *selected_variant = OptimizerVariant::HybridBlockwiseAdamW8Bit,
            },
        )?;
    let bytes = kamerton_contracts::v1::encode_optimizer_reset_event(event.representation())?;
    let identity = PayloadIdentity::from_bytes(&bytes)?;
    // When: history consumes the independently authenticated initialization and current ledger.
    let actual = authenticate_reset_history(
        &fixture.reset.plan,
        OptimizerVariant::AdamW32,
        &fixture.reset.initialization_record,
        fixture
            .candidate
            .state_and_ledger()
            .neuron_reset_generation_ledger(),
        Some((&bytes, &identity)),
    );
    // Then: self-consistent event bytes alone cannot stand in for the missing join.
    assert_eq!(
        actual.err(),
        Some(OptimizerResetError::InvalidAuthority(
            "last reset event lineage"
        ))
    );
    Ok(())
}

#[rstest]
#[case::missing_coordinate(false, "last reset selected coordinate")]
#[case::changed_generation(true, "last reset selected generation")]
fn should_refuse_history_when_selected_generation_is_not_present_in_its_bound_ledger(
    #[case] changed: bool,
    #[case] reason: &'static str,
) -> Result<(), Box<dyn Error>> {
    // Given: an event correctly bound to altered ledger bytes, but its selected coordinate/count contradicts them.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let old = fixture
        .candidate
        .state_and_ledger()
        .neuron_reset_generation_ledger();
    let mut entries = old.entries().to_vec();
    if changed {
        entries[0] = NeuronResetGenerationEntry::new(0, 0, 2)?;
    } else {
        entries.remove(0);
    }
    let ledger =
        NeuronResetGenerationLedger::new(old.initialization_event_identity_sha256(), entries)?;
    let post_ledger = sha256_hex(&super::neuron_reset_ledger_codec::encode_ledger(
        &fixture.reset.plan,
        &ledger,
    )?);
    let event = with_modified_event(fixture.candidate.event(), |values, _| {
        values.post_generation_ledger_sha256 = &post_ledger;
    })?;
    let bytes = kamerton_contracts::v1::encode_optimizer_reset_event(event.representation())?;
    // When: exact ledger identity succeeds and selected generations are joined independently.
    let actual = authenticate_reset_history(
        &fixture.reset.plan,
        OptimizerVariant::AdamW32,
        &fixture.reset.initialization_record,
        &ledger,
        Some((&bytes, &PayloadIdentity::from_bytes(&bytes)?)),
    );
    // Then: the precise selected-coordinate/count mismatch refuses without changing either native value.
    assert_eq!(
        actual.err(),
        Some(OptimizerResetError::InvalidAuthority(reason))
    );
    assert_eq!(old.entries()[0].neuron_reset_generation(), 1);
    Ok(())
}

#[test]
fn should_refuse_before_event_admission_when_ledger_does_not_belong_to_initialization()
-> Result<(), Box<dyn Error>> {
    // Given: a native ledger whose root identity names another ordinary initialization record.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let old = fixture
        .candidate
        .state_and_ledger()
        .neuron_reset_generation_ledger();
    let ledger = NeuronResetGenerationLedger::new(&"f".repeat(64), old.entries().to_vec())?;
    let bytes = fixture.candidate.event_payload();
    // When: the native history owner authenticates the ordinary record's model, seed and lineage.
    let observed = authenticate_reset_history(
        &fixture.reset.plan,
        OptimizerVariant::AdamW32,
        &fixture.reset.initialization_record,
        &ledger,
        Some((bytes, &PayloadIdentity::from_bytes(bytes)?)),
    );
    // Then: a self-consistent event cannot replace the required current initialization-to-ledger join.
    assert_eq!(
        observed.err(),
        Some(OptimizerResetError::InvalidAuthority(
            "ordinary initialization lineage"
        ))
    );
    Ok(())
}
