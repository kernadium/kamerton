//! Closed producer authority and malformed-container failures precede any cache consumer output.

use crate::cached_backward_cases::{cached_consumer, produce};
use crate::fixture::Fixture;
use crate::report_mutation::{artifact, bind, field, initial_element, string};
use crate::source_context::parse_json;
use crate::training_fixture::run_verb;
use kamerton_contracts::v1::{ProtocolJsonValue as Json, canonicalize_protocol_json};
use kamerton_educational::configuration::LossIdentity;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::backward_empty("backward-from-cache", 0)]
#[case::backward_duplicate("backward-from-cache", 2)]
#[case::dump_empty("dump-activations", 0)]
#[case::dump_duplicate("dump-activations", 2)]
fn should_require_exactly_one_cache_snapshot_before_consumer_publication(
    #[case] verb: &str,
    #[case] count: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: an actual cache with either no snapshot or two identical, otherwise valid snapshots.
    let mut producer = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    produce(&mut producer)?;
    let mut consumer = cached_consumer(&producer)?;
    let mut report = parse_json(&consumer.inputs["activation_cache_report"])?;
    let snapshots = field(field(&mut report, "provenance")?, "snapshots")?;
    let original = initial_element(snapshots)?.clone();
    *snapshots = Json::Array(vec![original; count].into_boxed_slice());
    consumer.inputs.insert(
        "activation_cache_report".into(),
        canonicalize_protocol_json(&report)?,
    );
    if verb == "dump-activations" {
        crate::cache_republication_cases::configure_dump(&mut consumer)?;
    }
    // When: the real consumer admits the authenticated producer report.
    let result = run_verb(&consumer, verb, true)?;
    // Then: cardinality is a usage refusal even when the first duplicated snapshot is fully valid.
    assert_eq!(result.status.code(), Some(2), "{}", consumer.report()?);
    assert!(
        consumer
            .report()?
            .contains("one complete cache snapshot required")
    );
    assert_eq!(consumer.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
#[case::backward("backward-from-cache")]
#[case::dump("dump-activations")]
fn should_classify_authenticated_malformed_cache_as_artifact_io(
    #[case] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: malformed bytes with matching request and producer output content identities.
    let mut producer = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    produce(&mut producer)?;
    let mut consumer = cached_consumer(&producer)?;
    let mut report = parse_json(&consumer.inputs["activation_cache_report"])?;
    let bad = b"bad cache";
    bind(artifact(&mut report, "outputs", "activation_cache")?, bad)?;
    consumer
        .inputs
        .insert("activation_cache".into(), bad.to_vec());
    consumer.inputs.insert(
        "activation_cache_report".into(),
        canonicalize_protocol_json(&report)?,
    );
    if verb == "dump-activations" {
        crate::cache_republication_cases::configure_dump(&mut consumer)?;
    }
    // When: the authenticated container reaches the existing TensorPack decoder.
    let result = run_verb(&consumer, verb, true)?;
    // Then: malformed artifact bytes are exit 4, never runtime exit 1 or a partial publication.
    assert_eq!(result.status.code(), Some(4), "{}", consumer.report()?);
    assert!(consumer.report()?.contains("truncated file header"));
    assert_eq!(consumer.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
#[case::verb(
    "verb",
    false,
    2,
    "cache authority must be the original forward report"
)]
#[case::update(
    "update_evidence",
    false,
    4,
    "cache report has unrelated state evidence"
)]
#[case::state(
    "source_state_configuration_sha256",
    false,
    4,
    "cache report has unrelated state evidence"
)]
#[case::input_format("input_format", false, 4, "cache original input format differs")]
#[case::input_content(
    "input_content",
    false,
    2,
    "cache original input differs from producer"
)]
#[case::parameters("parameters", false, 2, "cache producer parameters differ")]
#[case::dump_content("dump_content", true, 2, "cache report output differs")]
#[case::dump_contract(
    "dump_contract",
    true,
    4,
    "producer report contract version is unsupported"
)]
fn should_refuse_closed_cache_authority_before_numerical_execution(
    #[case] mutation: &str,
    #[case] dumped: bool,
    #[case] code: i32,
    #[case] reason: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a real original forward report with one isolated cache authority defect.
    let mut producer = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    produce(&mut producer)?;
    let mut consumer = cached_consumer(&producer)?;
    if dumped {
        crate::cache_republication_cases::configure_dump(&mut consumer)?;
    }
    let mut report = parse_json(&consumer.inputs["activation_cache_report"])?;
    mutate(&mut report, mutation)?;
    consumer.inputs.insert(
        "activation_cache_report".into(),
        canonicalize_protocol_json(&report)?,
    );
    // When: the cache consumer joins the original producer before restoration or republication.
    let verb = if dumped {
        "dump-activations"
    } else {
        "backward-from-cache"
    };
    let result = run_verb(&consumer, verb, true)?;
    // Then: the exact intended refusal branch is reached and only its failure report is published.
    crate::training_fixture::assert_refusal_report(&consumer, &result, code, reason)
}

fn mutate(report: &mut Json, mutation: &str) -> Result<(), Box<dyn Error>> {
    match mutation {
        "verb" => *field(report, "verb")? = string("backward"),
        "update_evidence" | "source_state_configuration_sha256" => {
            *field(field(report, "provenance")?, mutation)? = string(&"a".repeat(64));
        }
        "input_format" => {
            let snapshot = initial_element(field(field(report, "provenance")?, "snapshots")?)?;
            let input = initial_element(field(snapshot, "input_artifact_identities")?)?;
            *field(input, "contract_id")? = string("kamerton:engine_protocol:1.0");
        }
        "input_content" => {
            *field(artifact(report, "inputs", "input")?, "sha256")? = string(&"a".repeat(64));
        }
        "parameters" => {
            *field(artifact(report, "inputs", "parameters")?, "sha256")? = string(&"a".repeat(64));
        }
        "dump_content" => {
            *field(artifact(report, "outputs", "activation_cache")?, "sha256")? =
                string(&"a".repeat(64));
        }
        "dump_contract" => *field(report, "contract_id")? = string("kamerton:engine_protocol:2.0"),
        _ => return Err("unknown authority mutation".into()),
    }
    Ok(())
}
