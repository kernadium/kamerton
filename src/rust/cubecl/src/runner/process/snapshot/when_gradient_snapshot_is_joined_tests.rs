//! The gradient-snapshot join: one allowed producer tuple, one record, one bound payload.

use std::error::Error;

use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineReport, EngineReportValues,
    ProtocolJsonValue, canonicalize_protocol_json, serialize_report,
};

use super::json_parser::parse_json;
use super::producer_bindings::gradient_snapshot_evidence;
use super::producer_report::{ProducerReport, ProducerReportError};
use super::request_schema::parse_execution;
use super::request_test_support::{EXECUTION, replace_last};
use super::snapshot_json::{array, content, object, string};

const PAYLOAD: &str = "3333333333333333333333333333333333333333333333333333333333333333";
const PARAMETERS: &str = "4444444444444444444444444444444444444444444444444444444444444444";
const CONFIGURATION: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const GENERATION: &str = "6666666666666666666666666666666666666666666666666666666666666666";
const FINGERPRINT: &str = "7777777777777777777777777777777777777777777777777777777777777777";
const INPUT: &str = "8888888888888888888888888888888888888888888888888888888888888888";
const TARGET: &str = "9999999999999999999999999999999999999999999999999999999999999999";

fn tensorpack(name: &str, sha256: &str) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        "kamerton:tensorpack:1.0".into(),
        "application/vnd.kamerton.tensorpack.v1".into(),
        format!("outputs/{name}.bin").into(),
        "8".into(),
        sha256.into(),
    )
}

fn gradient_record() -> ProtocolJsonValue {
    object(vec![
        (
            "snapshot_identity",
            object(vec![
                ("producer_verb", string("backward")),
                ("phase", string("backward")),
                ("type", string("gradient_snapshot_v1")),
                ("payload_artifact_name", string("gradient_snapshot")),
            ]),
        ),
        (
            "payload_inventory_identity",
            object(vec![(
                "artifact",
                content(&tensorpack("gradient_snapshot", PAYLOAD)),
            )]),
        ),
        (
            "input_artifact_identities",
            array([content(&tensorpack("input", INPUT))]),
        ),
        (
            "target_artifact_identity",
            content(&tensorpack("target", TARGET)),
        ),
        ("configuration_sha256", string(CONFIGURATION)),
        ("parameter_generation_id", string(GENERATION)),
        ("parameter_fingerprint_sha256", string(FINGERPRINT)),
    ])
}

/// Returns one canonical successful backward report with one gradient record, and the record.
fn backward_report() -> Result<(String, String), Box<dyn Error>> {
    let execution = parse_execution(parse_json(EXECUTION.as_bytes())?)?;
    let record = gradient_record();
    let provenance = object(vec![
        ("selftest", ProtocolJsonValue::Null),
        ("snapshots", array([record.clone()])),
        ("source_state_configuration_sha256", ProtocolJsonValue::Null),
        ("train_steps", array([])),
        ("update_evidence", ProtocolJsonValue::Null),
    ]);
    let report = EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "backward-1".into(),
        request_sha256: GENERATION.into(),
        verb: "backward".into(),
        status: "success".into(),
        exit_code: 0,
        requested_execution: execution.clone(),
        resolved_execution: execution,
        inputs: [
            tensorpack("input", INPUT),
            tensorpack("parameters", PARAMETERS),
            tensorpack("target", TARGET),
        ]
        .into(),
        outputs: [tensorpack("gradient_snapshot", PAYLOAD)].into(),
        refusal: None,
        error: None,
        capabilities: None,
        provenance,
    });
    let record = String::from_utf8(canonicalize_protocol_json(&record)?)?;
    Ok((String::from_utf8(serialize_report(&report)?)?, record))
}

/// Joins `text` as a decoded producer report to `snapshot` and names the outcome.
fn join(text: &str, snapshot: &ArtifactReference) -> Result<&'static str, Box<dyn Error>> {
    let report = ProducerReport::decode(text.as_bytes()).map_err(|error| format!("{error:?}"))?;
    Ok(match gradient_snapshot_evidence(&report, snapshot) {
        Ok(_) => "bound",
        Err(ProducerReportError::Unbound(_)) => "unbound",
        Err(ProducerReportError::Malformed(_)) => "malformed",
    })
}

/// Copies of one bound report, each breaking one binding, with the outcome each must have.
fn broken_joins(text: &str, record: &str) -> Result<Vec<(String, &'static str)>, Box<dyn Error>> {
    let producer = "\"producer_verb\":\"backward\"";
    let input = String::from_utf8(canonicalize_protocol_json(&content(&tensorpack(
        "input", INPUT,
    )))?)?;
    let identities = format!("\"input_artifact_identities\":[{input}]");
    Ok(vec![
        (
            text.replacen(producer, "\"producer_verb\":\"forward\"", 1)
                .replacen("\"verb\":\"backward\"", "\"verb\":\"forward\"", 1),
            "unbound",
        ),
        (
            text.replacen(producer, "\"producer_verb\":\"backward-from-cache\"", 1),
            "unbound",
        ),
        (
            text.replacen("\"phase\":\"backward\"", "\"phase\":\"forward\"", 1),
            "unbound",
        ),
        (
            text.replacen(
                "\"gradient_snapshot\",\"phase\"",
                "\"activation_cache\",\"phase\"",
                1,
            ),
            "unbound",
        ),
        (
            text.replacen(
                "\"snapshot_identity\":{",
                "\"snapshot_identity\":{\"annotation\":\"x\",",
                1,
            ),
            "malformed",
        ),
        (
            text.replacen(record, &format!("{record},{record}"), 1),
            "unbound",
        ),
        (
            text.replacen("\"gradient_snapshot_v1\"", "\"diagnostic_capture_v1\"", 1),
            "unbound",
        ),
        (replace_last(text, PAYLOAD, TARGET), "unbound"),
        (
            text.replacen(
                "\"name\":\"gradient_snapshot\"",
                "\"name\":\"gradients\"",
                1,
            ),
            "unbound",
        ),
        (
            text.replacen("\"name\":\"parameters\"", "\"name\":\"weights\"", 1),
            "unbound",
        ),
        (
            text.replacen(
                &identities,
                &format!("\"input_artifact_identities\":[{input},{input}]"),
                1,
            ),
            "malformed",
        ),
        (
            text.replacen(CONFIGURATION, &CONFIGURATION.to_uppercase(), 1),
            "malformed",
        ),
        (
            text.replacen(
                "\"target_artifact_identity\"",
                "\"target_artifact_identitz\"",
                1,
            ),
            "malformed",
        ),
    ])
}

#[test]
fn should_bind_the_single_record_when_an_allowed_producer_published_the_snapshot()
-> Result<(), Box<dyn Error>> {
    // Given: a backward report with one gradient record, and the same record from train-step.
    let (text, _) = backward_report()?;
    let train_step = text
        .replacen(
            "\"producer_verb\":\"backward\"",
            "\"producer_verb\":\"train-step\"",
            1,
        )
        .replacen("\"verb\":\"backward\"", "\"verb\":\"train-step\"", 1);
    let snapshot = tensorpack("gradient_snapshot", PAYLOAD);

    // When: the consumer's snapshot is joined to each report.
    let report = ProducerReport::decode(text.as_bytes()).map_err(|error| format!("{error:?}"))?;
    let evidence =
        gradient_snapshot_evidence(&report, &snapshot).map_err(|error| format!("{error:?}"))?;
    let other_producer = join(&train_step, &snapshot)?;

    // Then: the join yields the record's identities and the report's consumed parameters.
    assert_eq!(
        [
            &*evidence.configuration_sha256,
            &*evidence.parameter_generation_id,
            &*evidence.parameter_fingerprint_sha256,
        ],
        [CONFIGURATION, GENERATION, FINGERPRINT]
    );
    assert_eq!(
        [
            &*evidence.parameters.sha256,
            &*evidence.input.sha256,
            &*evidence.target.sha256,
        ],
        [PARAMETERS, INPUT, TARGET]
    );
    assert_eq!(other_producer, "bound");
    Ok(())
}

#[test]
fn should_refuse_the_join_when_one_binding_of_the_gradient_record_breaks()
-> Result<(), Box<dyn Error>> {
    // Given: copies of one bound report that each break one binding: the producer verb, the
    // tuple's producer, phase, payload name and closure, the single record, the payload, the
    // published output, the consumed parameters, one input, a digest and the target identity.
    let (text, record) = backward_report()?;
    let snapshot = tensorpack("gradient_snapshot", PAYLOAD);
    let broken = broken_joins(&text, &record)?;

    // When: each copy, and the intact report with another consumer snapshot, is joined.
    let mut outcomes = Vec::new();
    for (copy, _) in &broken {
        assert_ne!(copy, &text);
        outcomes.push(join(copy, &snapshot)?);
    }
    let other_snapshot = join(&text, &tensorpack("gradient_snapshot", TARGET))?;

    // Then: every broken binding is refused with its class.
    let expected = broken
        .iter()
        .map(|(_, outcome)| *outcome)
        .collect::<Vec<_>>();
    assert_eq!(outcomes, expected);
    assert_eq!(other_snapshot, "unbound");
    Ok(())
}
