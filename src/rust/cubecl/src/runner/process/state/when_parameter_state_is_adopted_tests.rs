//! Parameter-state adoption: the closed evidence of one optimizer update that published exactly
//! the consumer's parameters, bound to the report's own artifacts.

use std::error::Error;

use kamerton_contracts::v1::ArtifactReference;

use super::json_parser::parse_json;
use super::parameter_state::parameter_state_generation;
use super::producer_bindings::ContentIdentity;
use super::producer_report::{ProducerReport, ProducerReportError};
use super::request_schema::parse_execution;
use super::request_test_support::{EXECUTION, replace_last};
use super::update_evidence::{self, StateSide};

const BEFORE: &str = "abababababababababababababababababababababababababababababababab";
const AFTER: &str = "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd";

/// One artifact whose SHA-256 repeats `digit`.
fn artifact(name: &str, digit: char) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        "kamerton:tensorpack:1.0".into(),
        "application/vnd.kamerton.tensorpack.v1".into(),
        format!("{name}.bin").into(),
        "8".into(),
        digit.to_string().repeat(64).into(),
    )
}

/// Encodes one canonical successful apply-optimizer report binding `inputs` and `outputs`.
pub(super) fn encode_apply_state_report(
    inputs: &[ArtifactReference; 5],
    outputs: &[ArtifactReference; 4],
    before: &str,
    after: &str,
) -> Result<String, Box<dyn Error>> {
    let execution = parse_execution(parse_json(EXECUTION.as_bytes())?)?;
    let evidence = update_evidence::project(
        &StateSide {
            artifacts: [&inputs[3], &inputs[2], &inputs[1], &inputs[4]],
            generation: before,
            update_count: 0,
        },
        &StateSide {
            artifacts: [&outputs[2], &outputs[1], &outputs[0], &outputs[3]],
            generation: after,
            update_count: 1,
        },
        &inputs[0],
    );
    kamerton_host_runner::test_support::encode_apply_optimizer_report(
        execution,
        inputs.to_vec(),
        outputs.to_vec(),
        update_evidence::provenance(Vec::new(), evidence, &"f".repeat(64)),
    )
}

/// A canonical successful apply-optimizer report whose evidence binds its own artifacts.
fn apply_report() -> Result<String, Box<dyn Error>> {
    let inputs = [
        artifact("freeze_selection", '1'),
        artifact("optimizer_state", '2'),
        artifact("optimizer_state_tensorpack", '3'),
        artifact("parameters", '4'),
        artifact("neuron_reset_ledger", '5'),
    ];
    let outputs = [
        artifact("next_optimizer_state", '6'),
        artifact("next_optimizer_state_tensorpack", '7'),
        artifact("next_parameters", '8'),
        artifact("next_neuron_reset_ledger", '9'),
    ];
    encode_apply_state_report(&inputs, &outputs, BEFORE, AFTER)
}

/// Adopts from `text` for `parameters` and names the outcome.
fn adopt(text: &str, parameters: &ArtifactReference) -> Result<String, Box<dyn Error>> {
    let report = ProducerReport::decode(text.as_bytes()).map_err(|error| format!("{error:?}"))?;
    Ok(
        match parameter_state_generation(&report, &ContentIdentity::of(parameters)) {
            Ok(generation) => generation.into(),
            Err(ProducerReportError::Unbound(_)) => "unbound".into(),
            Err(ProducerReportError::Malformed(_)) => "malformed".into(),
        },
    )
}

/// Copies of one valid report, each breaking one rule, with the outcome each must have.
fn broken_reports(text: &str) -> Vec<(String, &'static str)> {
    let digits = |digit: char| digit.to_string().repeat(64);
    vec![
        (
            text.replacen("\"verb\":\"apply-optimizer\"", "\"verb\":\"backward\"", 1),
            "unbound",
        ),
        (
            text.replacen(
                "\"name\":\"next_parameters\"",
                "\"name\":\"next_weights\"",
                1,
            ),
            "unbound",
        ),
        (replace_last(text, &digits('8'), &digits('0')), "unbound"),
        (replace_last(text, &digits('4'), &digits('0')), "unbound"),
        (replace_last(text, &digits('7'), &digits('0')), "unbound"),
        (replace_last(text, &digits('1'), &digits('0')), "unbound"),
        (
            text.replacen(",\"update_count\":\"1\"}", "}", 1),
            "malformed",
        ),
        (
            text.replacen("\"after\":{", "\"after\":{\"annotation\":null,", 1),
            "malformed",
        ),
        (
            text.replacen(
                "\"update_evidence\":{",
                "\"update_evidence\":{\"_annotation\":null,",
                1,
            ),
            "malformed",
        ),
        (
            text.replacen("\"update_count\":\"1\"", "\"update_count\":\"2\"", 1),
            "unbound",
        ),
        (
            text.replacen("\"update_count\":\"0\"", "\"update_count\":\"00\"", 1),
            "malformed",
        ),
        (text.replacen(AFTER, &AFTER.to_uppercase(), 1), "malformed"),
        (
            replace_last(text, BEFORE, &BEFORE.to_uppercase()),
            "malformed",
        ),
    ]
}

#[test]
fn should_adopt_only_the_after_generation_when_the_update_published_these_parameters()
-> Result<(), Box<dyn Error>> {
    // Given: one apply-optimizer report whose evidence binds its own inputs and outputs.
    let text = apply_report()?;

    // When: its next parameters, and other parameter bytes, are joined as consumer parameters.
    let adopted = adopt(&text, &artifact("parameters", '8'))?;
    let other = adopt(&text, &artifact("parameters", '4'))?;

    // Then: only the published next parameters adopt, and only the after generation.
    assert_eq!(adopted, AFTER);
    assert_eq!(other, "unbound");
    Ok(())
}

#[test]
fn should_refuse_adoption_when_one_rule_of_the_update_evidence_breaks() -> Result<(), Box<dyn Error>>
{
    // Given: copies of one valid report that each break one rule: the producer, the published
    // output, each side's binding to the report's artifacts, the freeze identity, the closed
    // members, the single count advance, canonical counts and lowercase generations.
    let text = apply_report()?;
    let broken = broken_reports(&text);

    // When: each copy is joined for the published next parameters.
    let mut outcomes = Vec::new();
    for (copy, _) in &broken {
        assert_ne!(copy, &text);
        outcomes.push(adopt(copy, &artifact("parameters", '8'))?);
    }

    // Then: every broken rule refuses with its class.
    let expected = broken
        .iter()
        .map(|(_, outcome)| *outcome)
        .collect::<Vec<_>>();
    assert_eq!(outcomes, expected);
    Ok(())
}
