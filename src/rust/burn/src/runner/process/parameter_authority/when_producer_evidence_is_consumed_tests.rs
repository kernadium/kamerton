//! Host-only producer evidence controls; no numerical or device claim.

use super::{classify, update_generation};
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, EngineRequestValues, ProtocolJsonValue,
    SuccessfulProducerReport,
    snapshot_json::{array, content, object, string},
};
use kamerton_runner_support::{AuthenticatedInputs, authenticate_inputs};
use std::error::Error;
use std::path::Path;

const BEFORE: &str = "abababababababababababababababababababababababababababababababab";
const AFTER: &str = "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd";

fn artifact(name: &str, digit: char) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        "kamerton:tensorpack:1.0".into(),
        "application/vnd.kamerton.tensorpack.v1".into(),
        format!("{name}.tpk").into(),
        "8".into(),
        digit.to_string().repeat(64).into(),
    )
}

fn side(artifacts: &[ArtifactReference], generation: &str, count: u64) -> ProtocolJsonValue {
    object(vec![
        ("optimizer_state", content(&artifacts[0])),
        ("optimizer_state_tensorpack", content(&artifacts[1])),
        ("parameters", content(&artifacts[2])),
        ("neuron_reset_ledger", content(&artifacts[3])),
        ("parameter_generation_id", string(generation)),
        ("update_count", string(count)),
    ])
}

pub(super) fn report() -> Result<String, Box<dyn Error>> {
    let mut inputs = vec![
        artifact("optimizer_state", '1'),
        artifact("optimizer_state_tensorpack", '2'),
        artifact("parameters", '3'),
        artifact("neuron_reset_ledger", '4'),
    ];
    let outputs = vec![
        artifact("next_optimizer_state", '5'),
        artifact("next_optimizer_state_tensorpack", '6'),
        artifact("next_parameters", '7'),
        artifact("next_neuron_reset_ledger", '8'),
    ];
    let freeze = artifact("freeze_selection", '9');
    let evidence = object(vec![
        ("before", side(&inputs, BEFORE, 0)),
        ("after", side(&outputs, AFTER, 1)),
        ("freeze_selection_artifact_identity", content(&freeze)),
    ]);
    inputs.push(freeze);
    let execution = super::super::execution::admitted_execution();
    kamerton_host_runner::test_support::encode_apply_optimizer_report(
        execution,
        inputs,
        outputs,
        object(vec![
            ("snapshots", array([])),
            ("update_evidence", evidence),
            ("train_steps", array([])),
            ("source_state_configuration_sha256", string("f".repeat(64))),
            ("selftest", ProtocolJsonValue::Null),
        ]),
    )
}

fn adopt(text: &str, event: bool) -> Result<String, (u8, String)> {
    let report = SuccessfulProducerReport::decode(text.as_bytes()).map_err(classify)?;
    update_generation(&report, event)
}

#[test]
fn should_adopt_opaque_update_generation_and_refuse_reset_event_on_update()
-> Result<(), Box<dyn Error>> {
    // Given: closed self-bound update evidence with a deliberately opaque later generation.
    let text = report()?;
    // When: adopt the self-bound update evidence without a reset event.
    let observed = adopt(&text, false);
    // Then: preserve its opaque generation, and reject a reset event attached to an update.
    assert_eq!(observed, Ok(AFTER.into()));
    assert_eq!(adopt(&text, true).err().map(|failure| failure.0), Some(2));
    Ok(())
}

#[test]
fn should_distinguish_malformed_update_evidence_from_value_contradictions()
-> Result<(), Box<dyn Error>> {
    // Given: one valid producer and independent malformed/contradictory copies.
    let text = report()?;
    let cases = [
        (
            text.replace("\"update_count\":\"1\"", "\"update_count\":\"2\""),
            2,
        ),
        (text.replace(AFTER, BEFORE), 2),
        (
            text.replace("\"verb\":\"apply-optimizer\"", "\"verb\":\"backward\""),
            2,
        ),
        (
            text.replace("\"after\":{", "\"after\":{\"annotation\":null,"),
            4,
        ),
        (
            text.replace("\"update_count\":\"1\"", "\"update_count\":null"),
            4,
        ),
        (
            text.replace(
                "kamerton:engine_protocol:1.0",
                "kamerton:engine_protocol:9.0",
            ),
            4,
        ),
    ];
    for (copy, expected) in cases {
        // When: adopt each independently mutated producer report.
        let observed = adopt(&copy, false).err().map(|failure| failure.0);
        // Then: each actual mutation reaches its exact registered refusal class.
        assert_ne!(copy, text);
        assert_eq!(observed, Some(expected));
    }
    Ok(())
}

fn authenticated_adoption(
    text: &str,
    has_report: bool,
    has_event: bool,
) -> Result<Result<Option<crate::BurnParameterGenerationId>, super::Failure>, Box<dyn Error>> {
    use crate::process::when_ordinary_boundary_is_admitted_tests::{Fixture, base_request};
    use kamerton_cryptography::sha256_hex;
    let fixture = Fixture::new()?;
    let parameters = b"12345678";
    std::fs::write(fixture.0.join("parameters.tpk"), parameters)?;
    std::fs::write(fixture.0.join("report.json"), text)?;
    std::fs::write(fixture.0.join("event.json"), b"{}")?;
    let reference = |name: &str, path: &str, bytes: &[u8], contract: &str, media: &str| {
        ArtifactReference::new(
            name.into(),
            contract.into(),
            media.into(),
            path.into(),
            bytes.len().to_string().into(),
            sha256_hex(bytes).into(),
        )
    };
    let mut inputs = vec![reference(
        "parameters",
        "parameters.tpk",
        parameters,
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    )];
    if has_report {
        inputs.push(reference(
            "parameter_state_report",
            "report.json",
            text.as_bytes(),
            "kamerton:engine_protocol:1.0",
            "application/json",
        ));
    }
    if has_event {
        inputs.push(reference(
            "last_reset_event",
            "event.json",
            b"{}",
            "kamerton:engine_protocol:1.0",
            "application/json",
        ));
    }
    let base = base_request(r#"{"batch_size":1,"loss_identity":null}"#)?;
    let (request, authenticated) =
        authenticated_request(&fixture.0, &base, ("consume-1", "forward"), inputs)?;
    Ok(super::adopt(&request, &authenticated))
}

/// Declares `inputs` on one ordinary request built over `base` and authenticates their bytes
/// from the fixture directory.
pub(super) fn authenticated_request(
    directory: &Path,
    base: &EngineRequest,
    (request_id, verb): (&str, &str),
    inputs: Vec<ArtifactReference>,
) -> Result<(EngineRequest, AuthenticatedInputs), Box<dyn Error>> {
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: request_id.into(),
        verb: verb.into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: inputs.into(),
        expected_outputs: Box::new([]),
    });
    let roles = request
        .inputs()
        .iter()
        .map(ArtifactReference::name)
        .collect::<Vec<_>>();
    let authenticated = authenticate_inputs(&directory.join("request.json"), &request, &roles)
        .map_err(|error| format!("{error:?}"))?;
    Ok((request, authenticated))
}

#[test]
fn should_join_only_the_authenticated_producer_parameters_and_require_event_pairing()
-> Result<(), Box<dyn Error>> {
    // Given: real authenticated file bytes, with the producer's role explicitly mapped to parameters.
    let text = report()?.replace(
        &"7".repeat(64),
        &kamerton_cryptography::sha256_hex(b"12345678"),
    );
    let expected = crate::BurnParameterGenerationId::parse(AFTER);
    // When: join exact authenticated producer content to the consumed parameter bytes.
    let observed = authenticated_adoption(&text, true, false)?;
    // Then: adopt its opaque generation; foreign content and unpaired events refuse.
    assert_eq!(observed, Ok(expected));
    assert_eq!(
        authenticated_adoption(&report()?, true, false)?
            .err()
            .map(|e| e.0),
        Some(2)
    );
    assert_eq!(authenticated_adoption(&text, false, false)?, Ok(None));
    assert_eq!(
        authenticated_adoption(&text, false, true)?
            .err()
            .map(|e| e.0),
        Some(2)
    );
    assert_eq!(
        authenticated_adoption(&text, true, true)?
            .err()
            .map(|e| e.0),
        Some(2)
    );
    Ok(())
}
