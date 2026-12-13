//! Host-side parameter_state_report and reset-neurons last_reset_event lineage joins.

use std::error::Error;

use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues,
    OptimizerResetCoordinate, OptimizerResetEvent, OptimizerResetEventSlice,
    OptimizerResetEventValues, OptimizerResetSelection, ProtocolJsonValue,
    encode_optimizer_reset_event,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::test_support::encode_successful_engine_report;
use kamerton_runner_support::authenticate_memory_inputs;

use super::last_reset_event;
use super::operation_failure::{OperationFailure, OperationFailureClass};
use super::request_test_support::{EXECUTION, PROTOCOL, STATE, TENSORPACK};
use super::snapshot_json::{array, object, string};
use super::state_report;
use super::when_parameter_state_is_adopted_tests::encode_apply_state_report;

const BEFORE: &str = "abababababababababababababababababababababababababababababababab";
const AFTER: &str = "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd";

fn state_ref(role: &str, bytes: &[u8]) -> ArtifactReference {
    let (contract, media) = match role {
        "optimizer_state"
        | "neuron_reset_ledger"
        | "next_optimizer_state"
        | "next_neuron_reset_ledger" => STATE,
        "parameter_state_report"
        | "last_reset_event"
        | "neuron_reset_event"
        | "freeze_selection" => PROTOCOL,
        _ => TENSORPACK,
    };
    ArtifactReference::new(
        role.into(),
        contract.into(),
        media.into(),
        format!("{role}.bin").into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}

fn consumer_request(inputs: Vec<ArtifactReference>) -> Result<EngineRequest, Box<dyn Error>> {
    let execution = super::request_schema::parse_execution(super::json_parser::parse_json(
        EXECUTION.as_bytes(),
    )?)?;
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "state-consumer-1".into(),
        verb: "apply-optimizer".into(),
        output_directory: "out".into(),
        requested_execution: execution,
        allow_substitution: false,
        configuration: object(vec![]),
        inputs: inputs.into(),
        expected_outputs: Box::new([]),
    }))
}

fn join_entries(
    entries: &[(&str, &[u8])],
    capture: &[&str],
    generation: &str,
) -> Result<Result<bool, OperationFailure>, Box<dyn Error>> {
    let req = consumer_request(entries.iter().map(|(r, b)| state_ref(r, b)).collect())?;
    let auth = authenticate_memory_inputs(&req, entries, capture).map_err(|e| format!("{e:?}"))?;
    Ok(state_report::join(&req, &auth, generation))
}

fn class_of<T>(res: Result<T, OperationFailure>) -> Option<OperationFailureClass> {
    res.err().map(|e| e.class)
}

fn canonical_reset_event(post_ledger_sha: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let values = OptimizerResetEventValues {
        action_identity_sha256: BEFORE,
        initialization_event_identity_sha256: BEFORE,
        policy_identity_sha256: None,
        parameter_seed: "0x0000000000000123",
        optimizer_variant_identifier: "adamw32",
        pre_parameter_generation_id: BEFORE,
        post_parameter_generation_id: AFTER,
        pre_generation_ledger_sha256: BEFORE,
        post_generation_ledger_sha256: post_ledger_sha,
    };
    let slice = OptimizerResetEventSlice::new(
        OptimizerResetSelection::new(OptimizerResetCoordinate::new(0, 1), 1, 1),
        BEFORE.into(),
        AFTER.into(),
        BEFORE.into(),
    );
    Ok(encode_optimizer_reset_event(&OptimizerResetEvent::new(
        values,
        vec![slice],
    )?)?)
}

fn apply_producer_bytes(next_bytes: [&[u8]; 4]) -> Result<Vec<u8>, Box<dyn Error>> {
    let inputs = [
        state_ref("freeze_selection", b"freeze"),
        state_ref("optimizer_state", b"src-desc"),
        state_ref("optimizer_state_tensorpack", b"src-tpk"),
        state_ref("parameters", b"src-param"),
        state_ref("neuron_reset_ledger", b"src-ledg"),
    ];
    let outputs = [
        state_ref("next_optimizer_state", next_bytes[1]),
        state_ref("next_optimizer_state_tensorpack", next_bytes[2]),
        state_ref("next_parameters", next_bytes[0]),
        state_ref("next_neuron_reset_ledger", next_bytes[3]),
    ];
    Ok(encode_apply_state_report(&inputs, &outputs, BEFORE, AFTER)?.into_bytes())
}

fn reset_provenance(source_cfg: Option<String>) -> ProtocolJsonValue {
    object(vec![
        ("selftest", ProtocolJsonValue::Null),
        ("snapshots", array([])),
        (
            "source_state_configuration_sha256",
            source_cfg.map_or(ProtocolJsonValue::Null, string),
        ),
        ("train_steps", array([])),
        ("update_evidence", ProtocolJsonValue::Null),
    ])
}

fn reset_producer_bytes(
    next_bytes: [&[u8]; 4],
    event_bytes: &[u8],
    provenance: ProtocolJsonValue,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let execution = super::request_schema::parse_execution(super::json_parser::parse_json(
        EXECUTION.as_bytes(),
    )?)?;
    let outputs = vec![
        state_ref("next_parameters", next_bytes[0]),
        state_ref("next_optimizer_state", next_bytes[1]),
        state_ref("next_optimizer_state_tensorpack", next_bytes[2]),
        state_ref("next_neuron_reset_ledger", next_bytes[3]),
        state_ref("neuron_reset_event", event_bytes),
    ];
    Ok(encode_successful_engine_report(
        "reset-neurons",
        "reset-producer-1",
        &"9".repeat(64),
        execution,
        Vec::new(),
        outputs,
        provenance,
    )?
    .into_bytes())
}

fn join_reset_report(
    next: [&[u8]; 4],
    report_bytes: &[u8],
    event_opt: Option<&[u8]>,
    capture: &[&str],
) -> Result<Result<bool, OperationFailure>, Box<dyn Error>> {
    let mut entries: Vec<(&str, &[u8])> = vec![
        ("parameters", next[0]),
        ("optimizer_state", next[1]),
        ("optimizer_state_tensorpack", next[2]),
        ("neuron_reset_ledger", next[3]),
        ("parameter_state_report", report_bytes),
    ];
    if let Some(ev) = event_opt {
        entries.push(("last_reset_event", ev));
    }
    join_entries(&entries, capture, AFTER)
}

#[test]
fn should_join_apply_optimizer_state_report_and_refuse_absent_or_mismatched_state()
-> Result<(), Box<dyn Error>> {
    // Given: a consumer with matching next-state artifacts plus variants omitting or mutating them.
    let next: [&[u8]; 4] = [b"next-p", b"next-d", b"next-t", b"next-l"];
    let report = apply_producer_bytes(next)?;
    let roles = [
        ("parameters", next[0]),
        ("optimizer_state", next[1]),
        ("optimizer_state_tensorpack", next[2]),
        ("neuron_reset_ledger", next[3]),
    ];
    let mut with_report = roles.to_vec();
    with_report.push(("parameter_state_report", report.as_slice()));
    let mut wrong_param = with_report.clone();
    wrong_param[0].1 = b"foreign";
    let cap = &["parameter_state_report"];
    // When: evaluate absent report, valid join, wrong descriptor generation, mismatch, and unauth.
    let without_report = join_entries(&roles, &[], AFTER)?;
    let joined = join_entries(&with_report, cap, AFTER)?;
    let wrong_gen = join_entries(&with_report, cap, BEFORE)?;
    let wrong_state = join_entries(&wrong_param, cap, AFTER)?;
    let unauthenticated = join_entries(&with_report, &[], AFTER)?;
    // Then: absent yields false, exact match yields true, and every divergence fails cleanly.
    assert_eq!(without_report.ok(), Some(false));
    assert_eq!(joined.ok(), Some(true));
    assert_eq!(class_of(wrong_gen), Some(OperationFailureClass::Usage));
    assert_eq!(class_of(wrong_state), Some(OperationFailureClass::Usage));
    assert_eq!(class_of(unauthenticated), Some(OperationFailureClass::Io));
    Ok(())
}

#[test]
fn should_join_reset_neurons_state_report_and_refuse_invalid_provenance_or_event()
-> Result<(), Box<dyn Error>> {
    // Given: a reset-neurons report bound to its canonical event plus tampered provenance/ledger.
    let next: [&[u8]; 4] = [b"rst-p", b"rst-d", b"rst-t", b"rst-l"];
    let event = canonical_reset_event(&sha256_hex(next[3]))?;
    let bad_ledger_event = canonical_reset_event(&"0".repeat(64))?;
    let valid_prov = reset_provenance(Some("f".repeat(64)));
    let valid_report = reset_producer_bytes(next, &event, valid_prov.clone())?;
    let bad_prov_report = reset_producer_bytes(next, &event, reset_provenance(None))?;
    let bad_ledger_report = reset_producer_bytes(next, &bad_ledger_event, valid_prov)?;
    let both = &["parameter_state_report", "last_reset_event"];
    let report_only = &["parameter_state_report"];
    // When: evaluate valid reset join, malformed provenance, missing/foreign/unauth event, bad ledger.
    let ok = join_reset_report(next, &valid_report, Some(&event), both)?;
    let bad_prov = join_reset_report(next, &bad_prov_report, Some(&event), both)?;
    let no_ev = join_reset_report(next, &valid_report, None, report_only)?;
    let foreign_ev = join_reset_report(next, &valid_report, Some(b"{}"), both)?;
    let unauth_ev = join_reset_report(next, &valid_report, Some(&event), report_only)?;
    let bad_ledg = join_reset_report(next, &bad_ledger_report, Some(&bad_ledger_event), both)?;
    // Then: valid join succeeds; provenance/unauth fail as Io and semantic mismatches fail as Usage.
    assert_eq!(ok.ok(), Some(true));
    assert_eq!(class_of(bad_prov), Some(OperationFailureClass::Io));
    assert_eq!(class_of(no_ev), Some(OperationFailureClass::Usage));
    assert_eq!(class_of(foreign_ev), Some(OperationFailureClass::Usage));
    assert_eq!(class_of(unauth_ev), Some(OperationFailureClass::Io));
    assert_eq!(class_of(bad_ledg), Some(OperationFailureClass::Usage));
    assert_eq!(
        class_of(last_reset_event::decode(b"{")),
        Some(OperationFailureClass::Io)
    );
    Ok(())
}
