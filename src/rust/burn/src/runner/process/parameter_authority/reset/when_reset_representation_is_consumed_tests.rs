//! The Burn consumer retains current semantic meaning and canonical-roundtrip policy.

use super::{decode, generation};
use crate::process::parameter_authority::when_producer_evidence_is_consumed_tests::authenticated_request;
use crate::process::when_ordinary_boundary_is_admitted_tests::{Fixture, base_request};
use kamerton_configuration::neuron_reset_prng_identity;
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, OptimizerResetCoordinate, OptimizerResetEvent,
    OptimizerResetEventSlice, OptimizerResetEventValues, OptimizerResetSelection,
    ProtocolJsonValue, SuccessfulProducerReport, encode_optimizer_reset_event,
    snapshot_json::{array, object, string},
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::test_support::encode_successful_engine_report;
use std::error::Error;

fn event() -> Result<OptimizerResetEvent, Box<dyn Error>> {
    let before = "a".repeat(64);
    let after = "b".repeat(64);
    let values = OptimizerResetEventValues {
        action_identity_sha256: &before,
        initialization_event_identity_sha256: &after,
        policy_identity_sha256: None,
        parameter_seed: "0x0000000000000123",
        optimizer_variant_identifier: "adamw32",
        pre_parameter_generation_id: &before,
        post_parameter_generation_id: &after,
        pre_generation_ledger_sha256: &before,
        post_generation_ledger_sha256: &after,
    };
    let slice = OptimizerResetEventSlice::new(
        OptimizerResetSelection::new(OptimizerResetCoordinate::new(0, 1), 1, 1),
        before.clone(),
        after.clone(),
        before.clone(),
    );
    Ok(OptimizerResetEvent::new(values, vec![slice])?)
}

#[test]
fn should_roundtrip_current_reset_without_rederiving_opaque_generation()
-> Result<(), Box<dyn Error>> {
    // Given: valid reset evidence whose post-generation is deliberately not a private hash.
    let event = event()?;
    let bytes = encode_optimizer_reset_event(&event)?;
    // When: decode the current canonical reset representation.
    let decoded = decode(&bytes).map_err(|failure| failure.1)?;
    // Then: preserve every value and the exact canonical bytes, including opaque generation.
    assert_eq!(decoded, event);
    assert_eq!(decoded.post_parameter_generation_id(), "b".repeat(64));
    assert_eq!(encode_optimizer_reset_event(&decoded)?, bytes);
    Ok(())
}

#[test]
fn should_refuse_foreign_meanings_and_noncanonical_reset_grammar() -> Result<(), Box<dyn Error>> {
    // Given: independently mutated meanings, schema, variant and canonical grammar fields.
    let text = String::from_utf8(encode_optimizer_reset_event(&event()?)?)?;
    let copies = [
        text.replace(neuron_reset_prng_identity()?, &"0".repeat(64)),
        text.replace("cohort_bias_correction_freeze_reset_v1", "foreign_age_v1"),
        text.replace(
            "\"schema\":\"kamerton.neuron-reset-event/v1\"",
            "\"schema\":\"kamerton.neuron-reset-event/v2\"",
        ),
        text.replace("adamw32", "unknown"),
        text.replace("0x0000000000000123", "0x123"),
        text.replace("\"block_number\":\"0\"", "\"block_number\":\"00\""),
        format!("{text}\n"),
    ];
    for copy in copies {
        // When: decode the independently malformed authenticated reset bytes.
        let observed = decode(copy.as_bytes()).err().map(|failure| failure.0);
        // Then: actual mutations remain format error 4.
        assert_ne!(copy, text);
        assert_eq!(observed, Some(4));
    }
    Ok(())
}

fn reset_report_bytes(
    event_bytes: &[u8],
    ledger_sha: &str,
    provenance: ProtocolJsonValue,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let execution = crate::process::execution::admitted_execution();
    let outputs = vec![
        ArtifactReference::new(
            "neuron_reset_event".into(),
            ENGINE_PROTOCOL_CONTRACT_ID.into(),
            "application/json".into(),
            "event.json".into(),
            event_bytes.len().to_string().into(),
            sha256_hex(event_bytes).into(),
        ),
        ArtifactReference::new(
            "next_neuron_reset_ledger".into(),
            "kamerton:optimizer_state:1.0".into(),
            "application/json".into(),
            "ledger.json".into(),
            "2".into(),
            ledger_sha.into(),
        ),
    ];
    let encoded = encode_successful_engine_report(
        "reset-neurons",
        "reset-producer",
        &"9".repeat(64),
        execution,
        Vec::new(),
        outputs,
        provenance,
    )?;
    Ok(encoded.into_bytes())
}

fn write_event_fixture(event_bytes: &[u8]) -> Result<(Fixture, ArtifactReference), Box<dyn Error>> {
    let fixture = Fixture::new()?;
    std::fs::write(fixture.0.join("event.json"), event_bytes)?;
    let event_ref = ArtifactReference::new(
        "last_reset_event".into(),
        ENGINE_PROTOCOL_CONTRACT_ID.into(),
        "application/json".into(),
        "event.json".into(),
        event_bytes.len().to_string().into(),
        sha256_hex(event_bytes).into(),
    );
    Ok((fixture, event_ref))
}

fn valid_reset_provenance() -> ProtocolJsonValue {
    object(vec![
        ("selftest", ProtocolJsonValue::Null),
        ("snapshots", array([])),
        ("source_state_configuration_sha256", string("f".repeat(64))),
        ("train_steps", array([])),
        ("update_evidence", ProtocolJsonValue::Null),
    ])
}

#[test]
fn should_adopt_post_reset_generation_when_reset_producer_report_and_event_join()
-> Result<(), Box<dyn Error>> {
    // Given: one authenticated reset-neurons producer report joined to its canonical reset event.
    let reset_event = event()?;
    let event_bytes = encode_optimizer_reset_event(&reset_event)?;
    let report_bytes = reset_report_bytes(
        &event_bytes,
        reset_event.post_generation_ledger_sha256(),
        valid_reset_provenance(),
    )?;
    let report = SuccessfulProducerReport::decode(&report_bytes).map_err(|e| format!("{e:?}"))?;
    let (fixture, event_ref) = write_event_fixture(&event_bytes)?;
    let base = base_request("null")?;
    let (_, authenticated) = authenticated_request(
        &fixture.0,
        &base,
        ("consume-reset", "apply-optimizer"),
        vec![event_ref.clone()],
    )?;
    // When: join the reset producer report with its authenticated last_reset_event.
    let adopted = generation(&report, Some(&event_ref), &authenticated);
    // Then: adopt the exact post-reset parameter generation identity.
    assert_eq!(adopted, Ok("b".repeat(64)));
    Ok(())
}

#[test]
fn should_refuse_malformed_provenance_missing_event_or_mismatched_ledger_on_reset_join()
-> Result<(), Box<dyn Error>> {
    // Given: canonical reset event bytes and authenticated inputs for positive and negative joins.
    let reset_event = event()?;
    let event_bytes = encode_optimizer_reset_event(&reset_event)?;
    let (fixture, event_ref) = write_event_fixture(&event_bytes)?;
    let foreign_ref = ArtifactReference::new(
        "last_reset_event".into(),
        ENGINE_PROTOCOL_CONTRACT_ID.into(),
        "application/json".into(),
        "event.json".into(),
        "2".into(),
        sha256_hex(b"{}").into(),
    );
    let base = base_request("null")?;
    let (_, authenticated) = authenticated_request(
        &fixture.0,
        &base,
        ("consume-reset", "apply-optimizer"),
        vec![event_ref.clone()],
    )?;
    let (_, empty_auth) = authenticated_request(
        &fixture.0,
        &base,
        ("consume-reset-empty", "apply-optimizer"),
        vec![],
    )?;
    let valid_report_bytes = reset_report_bytes(
        &event_bytes,
        reset_event.post_generation_ledger_sha256(),
        valid_reset_provenance(),
    )?;
    let valid_report =
        SuccessfulProducerReport::decode(&valid_report_bytes).map_err(|e| format!("{e:?}"))?;
    let bad_ledger_bytes =
        reset_report_bytes(&event_bytes, &"e".repeat(64), valid_reset_provenance())?;
    let bad_ledger_report =
        SuccessfulProducerReport::decode(&bad_ledger_bytes).map_err(|e| format!("{e:?}"))?;
    let bad_prov_bytes = reset_report_bytes(
        &event_bytes,
        reset_event.post_generation_ledger_sha256(),
        object(vec![
            ("selftest", ProtocolJsonValue::Null),
            ("snapshots", array([])),
            ("source_state_configuration_sha256", ProtocolJsonValue::Null),
            ("train_steps", array([])),
            ("update_evidence", ProtocolJsonValue::Null),
        ]),
    )?;
    let bad_prov_report =
        SuccessfulProducerReport::decode(&bad_prov_bytes).map_err(|e| format!("{e:?}"))?;
    // When: evaluate each malformed provenance, missing/foreign event, or ledger mismatch.
    let bad_prov = generation(&bad_prov_report, Some(&event_ref), &authenticated);
    let missing_event = generation(&valid_report, None, &authenticated);
    let foreign_event = generation(&valid_report, Some(&foreign_ref), &authenticated);
    let unauthenticated = generation(&valid_report, Some(&event_ref), &empty_auth);
    let bad_ledger = generation(&bad_ledger_report, Some(&event_ref), &authenticated);
    // Then: classify provenance/authentication errors as 4 and semantic join mismatches as 2.
    assert_eq!(bad_prov.err().map(|failure| failure.0), Some(4));
    assert_eq!(missing_event.err().map(|failure| failure.0), Some(2));
    assert_eq!(foreign_event.err().map(|failure| failure.0), Some(2));
    assert_eq!(unauthenticated.err().map(|failure| failure.0), Some(4));
    assert_eq!(bad_ledger.err().map(|failure| failure.0), Some(2));
    Ok(())
}
