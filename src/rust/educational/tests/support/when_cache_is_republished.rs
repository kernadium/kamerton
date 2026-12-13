//! Dump is a no-batch republication, never an alternate cache producer.

use crate::cached_backward_cases::{cached_consumer, produce};
use crate::fixture::Fixture;
use crate::report_mutation::field;
use crate::source_context::parse_json;
use crate::training_fixture::{output, run_verb};
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_educational::configuration::LossIdentity;
use rstest::rstest;
use std::error::Error;

pub(crate) fn configure_dump(fixture: &mut Fixture) -> Result<(), Box<dyn Error>> {
    let mut configuration = parse_json(fixture.configuration.as_bytes())?;
    *field(&mut configuration, "workload_configuration")? = ProtocolJsonValue::Null;
    fixture.configuration = String::from_utf8(canonicalize_protocol_json(&configuration)?)?;
    fixture
        .inputs
        .retain(|role, _| role.starts_with("activation_cache"));
    fixture.outputs = vec!["activation_cache".into()];
    Ok(())
}

#[rstest]
#[case::backward("backward-from-cache")]
#[case::dump("dump-activations")]
fn should_refuse_a_dump_report_as_original_cache_authority(
    #[case] verb: &str,
    #[values(false, true)] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a real forward followed by a lawful byte-identical dump.
    let mut producer = Fixture::new(bf16, Some(LossIdentity::MeanSquaredError))?;
    produce(&mut producer)?;
    let mut dump = cached_consumer(&producer)?;
    configure_dump(&mut dump)?;
    assert_eq!(
        run_verb(&dump, "dump-activations", true)?.status.code(),
        Some(0),
        "{}",
        dump.report()?
    );
    let mut consumer = cached_consumer(&producer)?;
    consumer.inputs.insert(
        "activation_cache".into(),
        output(&dump, "activation_cache")?,
    );
    consumer.inputs.insert(
        "activation_cache_report".into(),
        dump.report()?.into_bytes(),
    );
    if verb == "dump-activations" {
        configure_dump(&mut consumer)?;
    }
    // When: a consumer is offered the republication report instead of original forward authority.
    let result = run_verb(&consumer, verb, true)?;
    // Then: no recursive report traversal or numerical fallback is admitted.
    assert_eq!(result.status.code(), Some(2), "{}", consumer.report()?);
    assert!(
        consumer
            .report()?
            .contains("cache authority must be the original forward report")
    );
    assert_eq!(consumer.output_names()?, ["report.json"]);
    Ok(())
}

#[test]
fn should_refuse_a_batch_workload_for_immutable_cache_dump() -> Result<(), Box<dyn Error>> {
    // Given: a real cache-only dump request retaining an inappropriate batch workload.
    let mut producer = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    produce(&mut producer)?;
    let mut dump = cached_consumer(&producer)?;
    dump.inputs
        .retain(|role, _| role.starts_with("activation_cache"));
    dump.outputs = vec!["activation_cache".into()];
    // When: immutable cache dump admission evaluates the batch-bearing request.
    assert_eq!(
        run_verb(&dump, "dump-activations", true)?.status.code(),
        Some(2)
    );
    // Then: the typed usage refusal publishes only its report and no cache bytes.
    assert!(dump.report()?.contains("dump requires a null workload"));
    assert_eq!(dump.output_names()?, ["report.json"]);
    Ok(())
}
