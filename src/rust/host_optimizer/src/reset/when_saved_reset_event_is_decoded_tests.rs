//! Current exact event admission, independent from fresh writer generation derivation.

use super::reset_event_test_support::{
    event_values, fixture, foreign_generation_event, replace_field, with_modified_event,
};
use super::{OptimizerResetError, OptimizerStateCodecError, PayloadIdentity, decode_reset_event};
use crate::configuration::OptimizerVariant;
use rstest::rstest;
use std::error::Error;

#[test]
fn should_refuse_unknown_shape_and_meaning_mutations_when_saved_reset_is_reauthenticated()
-> Result<(), Box<dyn Error>> {
    // Given: one real current reset event and independently authenticated semantic-only mutations.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let bytes = fixture.candidate.event_payload();
    let mutations = crate::configuration::test_support::semantic_record_mutations(
        bytes,
        kamerton_contracts::v1::consumed_versions::RecordMeaning::NeuronResetEvent,
    )?;
    assert_eq!(mutations.len(), 11);
    // When: exact current event admission reads each complete reauthenticated record.
    for (name, changed) in mutations {
        let refusal = decode_reset_event(
            &fixture.reset.plan,
            &changed,
            &PayloadIdentity::from_bytes(&changed)?,
        )
        .err();
        // Then: each wrong map or unsupported field shape fails its semantic authority, not its hash.
        assert_eq!(
            refusal,
            Some(OptimizerResetError::InvalidAuthority("event meanings")),
            "{name}"
        );
    }
    Ok(())
}

#[rstest]
#[case::adamw(OptimizerVariant::AdamW32, false)]
#[case::hybrid(OptimizerVariant::HybridBlockwiseAdamW8Bit, false)]
#[case::foreign_generation(OptimizerVariant::AdamW32, true)]
fn should_preserve_exact_saved_generation_when_current_event_authenticates(
    #[case] variant: OptimizerVariant,
    #[case] foreign: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: real native material/event bytes; the foreign control supplies an independently authenticated opaque generation.
    let fixture = fixture(variant)?;
    let (event, bytes, identity) = foreign_generation_event(fixture.candidate.event(), foreign)?;
    // When: the current reader authenticates exact bytes and closed fields without invoking the fresh writer.
    let observed = decode_reset_event(&fixture.reset.plan, &bytes, &identity)?;
    // Then: generation and all event bytes remain unchanged, including a generation outside rust_educational's own hash formula.
    assert_eq!(observed, event);
    assert_eq!(
        kamerton_contracts::v1::encode_optimizer_reset_event(observed.representation())?,
        bytes
    );
    let shared = kamerton_contracts::v1::OptimizerResetEvent::new(
        event_values(&event),
        event.selected_slices().to_vec(),
    )?;
    assert_eq!(
        kamerton_contracts::v1::encode_optimizer_reset_event(&shared)?,
        bytes
    );
    if foreign {
        assert_ne!(
            observed.post_parameter_generation_id(),
            fixture.candidate.event().post_parameter_generation_id()
        );
    }
    Ok(())
}

#[rstest]
#[case::wrong_digest(false)]
#[case::wrong_extent(true)]
fn should_return_no_event_when_declared_saved_bytes_do_not_authenticate(
    #[case] extent: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a real event with one mismatched request-owned extent or digest.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let bytes = fixture.candidate.event_payload();
    let wrong_digest = "f".repeat(64);
    let identity = PayloadIdentity::new(
        bytes.len() as u64 + u64::from(extent),
        if extent {
            fixture.candidate.event_sha256()
        } else {
            &wrong_digest
        },
    )?;
    // When: decoding authenticates before examining any event fields.
    let observed = decode_reset_event(&fixture.reset.plan, bytes, &identity);
    // Then: no typed event or regenerated identity is returned.
    assert_eq!(
        observed.err(),
        Some(OptimizerStateCodecError::ResetEventAuthenticationFailed.into())
    );
    Ok(())
}

#[rstest]
#[case::newline("newline")]
#[case::bom("bom")]
#[case::utf8("utf8")]
#[case::unknown("unknown")]
#[case::duplicate("duplicate")]
#[case::leading_zero("leading_zero")]
#[case::boolean_coordinate("boolean_coordinate")]
#[case::quoted_generation("quoted_generation")]
#[case::fraction_generation("fraction_generation")]
#[case::bad_digest("bad_digest")]
#[case::bad_policy("bad_policy")]
#[case::truncated("truncated")]
fn should_refuse_authenticated_bytes_when_saved_event_encoding_is_not_closed_canonical(
    #[case] defect: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: authenticated adjacent bytes with one invalid canonical event encoding.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let bytes = malformed(fixture.candidate.event_payload(), defect)?;
    let identity = PayloadIdentity::from_bytes(&bytes)?;
    // When: the exact event codec reads the complete closed grammar.
    let observed = decode_reset_event(&fixture.reset.plan, &bytes, &identity);
    // Then: authenticated JSON/container defects remain the existing I/O codec class.
    assert_eq!(
        observed.err(),
        Some(OptimizerStateCodecError::InvalidResetEvent.into())
    );
    Ok(())
}

fn malformed(bytes: &[u8], defect: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let text = std::str::from_utf8(bytes)?;
    Ok(match defect {
        "newline" => format!("{text}\n").into_bytes(),
        "bom" => [b"\xef\xbb\xbf".as_slice(), bytes].concat(),
        "utf8" => [bytes, &[255]].concat(),
        "unknown" => text
            .replacen("\"schema\":", "\"schema_unknown\":", 1)
            .into_bytes(),
        "duplicate" => text
            .replacen("\"schema\":", "\"schema\":\"duplicate\",\"schema\":", 1)
            .into_bytes(),
        "truncated" => bytes[..bytes.len() - 1].to_vec(),
        _ => malformed_scalar(bytes, defect)?,
    })
}

fn malformed_scalar(bytes: &[u8], defect: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let (field, value) = match defect {
        "leading_zero" => ("block_number", "\"00\""),
        "boolean_coordinate" => ("block_number", "true"),
        "quoted_generation" => ("neuron_reset_generation", "\"1\""),
        "fraction_generation" => ("neuron_reset_generation", "1.5"),
        "bad_digest" => ("up_projection_row", "\"not-sha256\""),
        "bad_policy" => ("policy_identity_sha256", "false"),
        _ => return Err("defect".into()),
    };
    replace_field(bytes, field, value)
}

fn decode_mutated_event(
    field: &str,
    replacement: &str,
) -> Result<Option<OptimizerResetError>, Box<dyn Error>> {
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let bytes = replace_field(fixture.candidate.event_payload(), field, replacement)?;
    Ok(decode_reset_event(
        &fixture.reset.plan,
        &bytes,
        &PayloadIdentity::from_bytes(&bytes)?,
    )
    .err())
}

#[rstest]
#[case::block("block_number", "\"1\"")]
#[case::intermediate("intermediate_index", "\"3\"")]
#[case::cohort("update_cohort_ordinal", "\"99\"")]
#[case::generation_zero("neuron_reset_generation", "0")]
#[case::generation_exhausted("neuron_reset_generation", "30023998")]
fn should_refuse_semantic_selection_when_saved_event_coordinate_or_cohort_is_not_plan_owned(
    #[case] field: &str,
    #[case] replacement: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: valid canonical event bytes whose selected field contradicts the current plan or PRNG domain.
    // When: authentication and syntax succeed before plan validation.
    let observed = decode_mutated_event(field, replacement)?;
    // Then: the typed selection refusal is preserved, not a partial event.
    assert_eq!(observed, Some(OptimizerResetError::InvalidSelection));
    Ok(())
}

#[rstest]
#[case::empty(0)]
#[case::duplicate(1)]
#[case::descending(2)]
fn should_refuse_selection_when_saved_event_slices_are_empty_or_not_strictly_ordered(
    #[case] defect: u8,
) -> Result<(), Box<dyn Error>> {
    // Given: a real two-coordinate event with one adjacent sequence defect.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let event = fixture.candidate.event();
    let existing = event.selected_slices();
    let mut malformed_slices = existing.to_vec();
    match defect {
        0 => malformed_slices.clear(),
        1 => malformed_slices[1] = existing[0].clone(),
        _ => malformed_slices.reverse(),
    }
    let bytes = kamerton_contracts::v1::encode_optimizer_reset_event_values(
        &event_values(event),
        &malformed_slices,
        true,
    )?;
    // When: the codec checks canonical coordinate order and nonempty complete selection.
    let observed = decode_reset_event(
        &fixture.reset.plan,
        &bytes,
        &PayloadIdentity::from_bytes(&bytes)?,
    );
    // Then: no selection gets silently reordered or deduplicated.
    assert_eq!(observed.err(), Some(OptimizerResetError::InvalidSelection));
    Ok(())
}

#[rstest]
#[case::prng("neuron_reset_prng", "\"foreign_prng_v1\"", "event meanings")]
#[case::age("optimizer_age", "\"foreign_age_v1\"", "event meanings")]
#[case::schema("schema", "\"foreign\"", "event schema")]
#[case::variant("optimizer_variant", "\"foreign\"", "event optimizer variant")]
#[case::seed("parameter_seed", "\"0x0000000000000ABC\"", "event parameter seed")]
fn should_refuse_current_admission_when_saved_event_decision_or_domain_is_foreign(
    #[case] field: &str,
    #[case] replacement: &str,
    #[case] reason: &'static str,
) -> Result<(), Box<dyn Error>> {
    // Given: authenticated canonical bytes with one unsupported decision or closed semantic value.
    // When: the current reader checks semantic authority without rewriting the saved event.
    let observed = decode_mutated_event(field, replacement)?;
    // Then: it refuses the exact authority defect and never rewrites the saved event.
    assert_eq!(
        observed,
        Some(OptimizerResetError::InvalidAuthority(reason))
    );
    Ok(())
}

#[test]
fn should_refuse_before_parsing_when_saved_event_exceeds_its_model_derived_capture_bound()
-> Result<(), Box<dyn Error>> {
    // Given: a tiny model and an event extent beyond its closed-v1 maximum, with no corresponding allocation.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let identity = PayloadIdentity::new(
        super::state_payloads::MAXIMUM_MEMBER_BYTE_COUNT + 1,
        fixture.candidate.event_sha256(),
    )?;
    // When: the reader checks its model-derived upper bound before parsing the supplied bytes.
    let observed = decode_reset_event(
        &fixture.reset.plan,
        fixture.candidate.event_payload(),
        &identity,
    );
    // Then: it refuses the bounded admission rather than allocating the claimed extent.
    assert_eq!(
        observed.err(),
        Some(OptimizerStateCodecError::PayloadExtentOutOfBounds.into())
    );
    Ok(())
}

#[test]
fn should_refuse_history_generation_when_event_reuses_its_source_identity()
-> Result<(), Box<dyn Error>> {
    // Given: an exact canonical event whose alleged completed reset kept its source generation.
    let fixture = fixture(OptimizerVariant::AdamW32)?;
    let event = with_modified_event(fixture.candidate.event(), |values, _| {
        values.post_parameter_generation_id = values.pre_parameter_generation_id;
    })?;
    let bytes = kamerton_contracts::v1::encode_optimizer_reset_event(event.representation())?;
    // When: the reader enforces the universal new-generation property, not an engine-specific formula.
    let observed = decode_reset_event(
        &fixture.reset.plan,
        &bytes,
        &PayloadIdentity::from_bytes(&bytes)?,
    );
    // Then: reused source identity is a semantic refusal and never becomes saved authority.
    assert_eq!(
        observed.err(),
        Some(OptimizerResetError::InvalidAuthority(
            "event generation did not advance"
        ))
    );
    Ok(())
}
