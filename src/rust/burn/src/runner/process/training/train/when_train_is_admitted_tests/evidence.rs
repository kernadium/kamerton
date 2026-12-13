//! No device execution: exact source-role identity, scalar representation and failure publication.

use super::request;
use crate::process::{batch_identity, outcome, when_ordinary_boundary_is_admitted_tests::Fixture};
use kamerton_contracts::v1::{
    ProtocolJsonValue as Json, canonicalize_protocol_json, parse_json,
    snapshot_json::{field, string},
};
use kamerton_host_runner::request_roles::{
    train_request::TrainInputPair, train_sequence::StepIdentity,
};
use kamerton_runner_support::ArtifactPublicationPlan;
use std::error::Error;

fn step_record(pair: &TrainInputPair<'_>, loss: f32) -> Result<Json, (u8, String)> {
    let incoming = "a".repeat(64);
    let outgoing = "b".repeat(64);
    StepIdentity::new(pair.ordinal.clone(), pair.input, pair.target)
        .transition_json(loss, &incoming, &outgoing)
        .map_err(outcome::operation_failure)
}

#[test]
fn should_bind_step_content_with_stable_logical_roles_but_report_actual_roles()
-> Result<(), Box<dyn Error>> {
    // Given: identical bytes under phase and step-prefixed references; their paths are not read.
    let plain = request(&["input", "target"], "", None)?;
    let train = request(&["step_00000000_input", "step_00000000_target"], "", None)?;
    let first = batch_identity::of(&plain, ("input", "target")).map_err(|(_, reason)| reason)?;
    let second = batch_identity::of(&train, ("step_00000000_input", "step_00000000_target"))
        .map_err(|(_, reason)| reason)?;
    assert_eq!(first, second);
    let admission = super::super::admit(&train)?;
    // When: an already stored FP32 scalar is represented in a six-member step record.
    let record = step_record(&admission.steps[0], 0.1_f32).map_err(|(_, reason)| reason)?;
    let reread = parse_json(&canonicalize_protocol_json(&record)?)?;
    let Some(Json::Number(loss)) = field(&reread, "loss") else {
        return Err("loss absent".into());
    };
    // Then: no second FP32 rounding occurs; actual step role spelling survives in public evidence.
    assert_eq!(loss.parse::<f64>()?, f64::from(0.1_f32));
    assert_eq!(reread.object_members().ok_or("record absent")?.len(), 6);
    assert_eq!(
        field(
            &field(&reread, "input_artifact_identity").ok_or("input absent")?,
            "name"
        ),
        Some(string("step_00000000_input"))
    );
    assert_eq!(
        step_record(&admission.steps[0], f32::NAN),
        Err((3, "train loss is nonfinite".into()))
    );
    Ok(())
}

#[test]
fn should_publish_only_failure_and_source_when_actual_loss_record_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: the actual loss-record producer detects a nonfinite result after batch admission.
    let request = request(&["step_00000000_input", "step_00000000_target"], "", None)?;
    let admission = super::super::admit(&request)?;
    let (code, message) = step_record(&admission.steps[0], f32::NAN)
        .err()
        .ok_or("nonfinite loss record admitted")?;
    let fixture = Fixture::new()?;
    let digest = "a".repeat(64);
    let plan = ArtifactPublicationPlan::resolve(
        fixture.0.join("request.json"),
        fixture.0.join("out/report.json"),
        digest.as_str(),
        &request,
    )
    .map_err(|error| format!("{error:?}"))?;
    // When: numerical execution failure is represented after complete source-state admission.
    assert_eq!(
        outcome::state_failure(
            &request,
            &digest,
            &plan,
            code,
            &message,
            Some(&"c".repeat(64))
        ),
        Ok(3)
    );
    // Then: source provenance remains, but there is no adopted partial sequence or final artifact.
    let report = parse_json(&std::fs::read(fixture.0.join("out/report.json"))?)?;
    assert_eq!(
        field(&report, "status"),
        Some(string(kamerton_contracts::v1::NON_FINITE_STATUS))
    );
    assert_eq!(field(&report, "exit_code"), Some(Json::Number("3".into())));
    let provenance = field(&report, "provenance").ok_or("provenance absent")?;
    assert_eq!(
        field(&provenance, "source_state_configuration_sha256"),
        Some(string("c".repeat(64)))
    );
    assert_eq!(
        field(&provenance, "train_steps"),
        Some(Json::Array(Box::new([])))
    );
    assert_eq!(field(&provenance, "update_evidence"), Some(Json::Null));
    assert_eq!(field(&report, "outputs"), Some(Json::Array(Box::new([]))));
    for output in request.expected_outputs() {
        assert!(!fixture.0.join(output.path()).exists());
    }
    Ok(())
}
