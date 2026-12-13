//! Later parameter producers refuse unrelated and malformed evidence before publishing graph results.

use crate::parameter_state_cases::fixture;
use crate::report_mutation::{artifact, bind, field, string};
use crate::source_context::parse_json;
use crate::training_fixture::{output, run_verb};
use kamerton_contracts::v1::{ProtocolJsonValue as Json, canonicalize_protocol_json};
use kamerton_educational::{configuration::ParameterShapePlan, optimizer};
use rstest::rstest;
use std::error::Error;

#[test]
fn should_classify_malformed_reset_event_after_its_exact_content_join() -> Result<(), Box<dyn Error>>
{
    // Given: authenticated malformed event bytes matching the state producer's declared event output.
    let (_, mut consumer) = fixture(false, false, true)?;
    let event = b"{}";
    let mut report = parse_json(&consumer.inputs["parameter_state_report"])?;
    bind(
        artifact(&mut report, "outputs", "neuron_reset_event")?,
        event,
    )?;
    consumer
        .inputs
        .insert("last_reset_event".into(), event.to_vec());
    consumer.inputs.insert(
        "parameter_state_report".into(),
        canonicalize_protocol_json(&report)?,
    );
    // When: the event decoder, rather than the producer-output content join, refuses the artifact.
    let result = run_verb(&consumer, "backward", true)?;
    // Then: the registered artifact failure is exit 4 and no numerical output is published.
    assert_eq!(result.status.code(), Some(4), "{}", consumer.report()?);
    assert_eq!(consumer.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
#[case::verb("verb", false, 2, "parameter state producer verb is not allowed")]
#[case::selftest("selftest", false, 4, "state producer carries selftest evidence")]
#[case::reset_update("update_evidence", true, 4, "reset producer carries foreign evidence")]
#[case::reset_steps("train_steps", true, 4, "reset producer carries foreign evidence")]
#[case::reset_snapshots("snapshots", true, 4, "reset producer carries foreign evidence")]
#[case::reset_ledger("ledger", true, 2, "reset producer post-ledger identity differs")]
fn should_refuse_foreign_state_report_claims_before_parameter_adoption(
    #[case] mutation: &str,
    #[case] reset: bool,
    #[case] code: i32,
    #[case] reason: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: an actual successful state producer with exactly one unrelated provenance claim.
    let (_, mut consumer) = fixture(false, false, reset)?;
    let mut report = parse_json(&consumer.inputs["parameter_state_report"])?;
    match mutation {
        "verb" => *field(&mut report, "verb")? = string("forward"),
        "ledger" => {
            *field(
                artifact(&mut report, "outputs", "next_neuron_reset_ledger")?,
                "sha256",
            )? = string(&"a".repeat(64));
        }
        _ => {
            *field(field(&mut report, "provenance")?, mutation)? =
                Json::Array(vec![Json::Null].into_boxed_slice());
        }
    }
    consumer.inputs.insert(
        "parameter_state_report".into(),
        canonicalize_protocol_json(&report)?,
    );
    // When: ordinary backward authenticates the historical state before execution.
    let result = run_verb(&consumer, "backward", true)?;
    // Then: the exact intended refusal is classified and numerical output remains absent.
    crate::training_fixture::assert_refusal_report(&consumer, &result, code, reason)
}

#[rstest]
#[case::unbound(false)]
#[case::rebound(true)]
fn should_refuse_well_formed_foreign_reset_event_with_incompatible_producer(
    #[case] rebind: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: two actual reset producers select different coordinates in the same model.
    let (_, mut consumer) = fixture(false, false, true)?;
    let mut foreign = crate::reset_fixture::new(false, false)?;
    foreign.inputs.insert(
        "reset_selection".into(),
        br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"0"}]}"#.to_vec(),
    );
    assert_eq!(crate::reset_fixture::run(&foreign)?.status.code(), Some(0));
    let event = output(&foreign, "neuron_reset_event")?;
    let configuration = crate::reset_fixture::configuration(&foreign)?;
    optimizer::decode_reset_event(
        &ParameterShapePlan::new(configuration.model_configuration()),
        &event,
        &optimizer::PayloadIdentity::from_bytes(&event)?,
    )?;
    let mut report = parse_json(&consumer.inputs["parameter_state_report"])?;
    if rebind {
        bind(
            artifact(&mut report, "outputs", "neuron_reset_event")?,
            &event,
        )?;
    }
    consumer.inputs.insert("last_reset_event".into(), event);
    consumer.inputs.insert(
        "parameter_state_report".into(),
        canonicalize_protocol_json(&report)?,
    );
    // When: an event is foreign either at output identity or, after re-binding, at post-ledger identity.
    let result = run_verb(&consumer, "backward", true)?;
    // Then: a valid event alone is insufficient authority to adopt the other reset's parameters.
    assert_eq!(result.status.code(), Some(2), "{}", consumer.report()?);
    assert!(consumer.report()?.contains(if rebind {
        "reset producer post-ledger identity differs"
    } else {
        "artifact content differs from authenticated producer output"
    }));
    assert_eq!(consumer.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
#[case::ordinal("ordinal", 2, "train producer step chain differs")]
#[case::ordinal_type("ordinal_type", 4, "producer string required")]
#[case::ordinal_spelling("ordinal_spelling", 4, "train producer ordinal spelling is invalid")]
#[case::incoming("incoming", 2, "train producer step chain differs")]
#[case::outgoing_same("outgoing_same", 2, "train producer step generation did not advance")]
#[case::batch("batch", 2, "train producer batch identity differs")]
#[case::batch_type("batch_type", 4, "producer string required")]
#[case::final_generation("final_generation", 2, "train producer final generation differs")]
#[case::freeze("freeze", 2, "producer freeze provenance differs")]
#[case::state_content("state_content", 2, "producer update artifact differs")]
#[case::count("count", 2, "producer update count does not match executed steps")]
#[case::count_spelling("count_spelling", 4, "producer count is not canonical")]
#[case::unchanged_generation("unchanged_generation", 2, "producer generation did not advance")]
#[case::status("status", 2, "producer report is not successful")]
#[case::status_type("status_type", 4, "producer string required")]
#[case::contract_version(
    "contract_version",
    4,
    "producer report contract version is unsupported"
)]
#[case::exit_type("exit_type", 4, "producer exit code is not numeric")]
#[case::loss_type("loss_type", 4, "train producer loss is not numeric")]
#[case::loss_rounding("loss_rounding", 2, "train producer loss is not exact binary32")]
#[case::loss_range("loss_range", 2, "train producer loss is not exact binary32")]
#[case::noncanonical("noncanonical", 4, "parameter producer report is not canonical")]
#[case::duplicate_role("duplicate_role", 4, "duplicate producer artifact role")]
#[case::nontrain_steps("nontrain_steps", 4, "non-train producer has step evidence")]
fn should_distinguish_malformed_reports_from_contradictory_authority(
    #[case] mutation: &str,
    #[case] code: i32,
    #[case] reason: &str,
    #[values(false, true)] bf16: bool,
    #[values(false, true)] hybrid: bool,
    #[values("forward", "backward")] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a real producer report whose one changed claim is authenticated as new input bytes.
    let producer_verb = if mutation == "nontrain_steps" {
        "train-step"
    } else {
        "train"
    };
    let producer = crate::later_state_cases::produce(producer_verb, bf16, hybrid)?;
    let mut consumer = crate::training_fixture::new(bf16, hybrid, false)?;
    consumer
        .inputs
        .retain(|role, _| ["parameters", "input", "target"].contains(&role.as_str()));
    consumer
        .inputs
        .insert("parameters".into(), output(&producer, "next_parameters")?);
    consumer.outputs = if verb == "forward" {
        vec!["loss".into(), "output".into()]
    } else {
        vec!["gradient_snapshot".into(), "backward_output".into()]
    };
    let mut report = parse_json(producer.report()?.as_bytes())?;
    mutate_producer_report(&mut report, mutation)?;
    let mut payload = canonicalize_protocol_json(&report)?;
    if mutation == "noncanonical" {
        payload.push(b' ');
    }
    consumer
        .inputs
        .insert("parameter_state_report".into(), payload);
    // When: each graph consumer validates the historical report before arithmetic.
    let result = run_verb(&consumer, verb, true)?;
    // Then: malformed shape is format4, lawful contradictory values are usage2, with no output leak.
    crate::training_fixture::assert_refusal_report(&consumer, &result, code, reason)?;
    assert!(
        consumer
            .report()?
            .contains("\"source_state_configuration_sha256\":null")
    );
    Ok(())
}

fn mutate_producer_report(report: &mut Json, mutation: &str) -> Result<(), Box<dyn Error>> {
    match mutation {
        "status" => *field(report, "status")? = string("failed"),
        "contract_version" => {
            *field(report, "contract_id")? = string("kamerton:engine_protocol:2.0")
        }
        "status_type" => *field(report, "status")? = Json::Null,
        "exit_type" => *field(report, "exit_code")? = string("0"),
        "duplicate_role" => {
            let Json::Array(values) = field(report, "inputs")? else {
                return Err("inputs".into());
            };
            let mut duplicated = values.to_vec();
            duplicated.push(values[0].clone());
            *values = duplicated.into_boxed_slice();
        }
        "noncanonical" => {}
        _ => mutate_update_provenance(field(report, "provenance")?, mutation)?,
    }
    Ok(())
}

fn mutate_update_provenance(provenance: &mut Json, mutation: &str) -> Result<(), Box<dyn Error>> {
    if mutation == "nontrain_steps" {
        *field(provenance, "train_steps")? = Json::Array(vec![Json::Null].into_boxed_slice());
        return Ok(());
    }
    let update = field(provenance, "update_evidence")?;
    match mutation {
        "freeze" => {
            *field(
                field(update, "freeze_selection_artifact_identity")?,
                "sha256",
            )? = string(&"a".repeat(64))
        }
        "state_content" => {
            *field(field(field(update, "before")?, "parameters")?, "sha256")? =
                string(&"a".repeat(64))
        }
        "count" | "count_spelling" => {
            *field(field(update, "before")?, "update_count")? =
                string(if mutation == "count" { "1" } else { "00" })
        }
        "final_generation" => {
            *field(field(update, "after")?, "parameter_generation_id")? = string(&"a".repeat(64))
        }
        "unchanged_generation" => {
            let incoming = field(field(update, "before")?, "parameter_generation_id")?.clone();
            *field(field(update, "after")?, "parameter_generation_id")? = incoming;
        }
        _ => mutate_step_provenance(
            crate::report_mutation::initial_element(field(provenance, "train_steps")?)?,
            mutation,
        )?,
    }
    Ok(())
}

fn mutate_step_provenance(step: &mut Json, mutation: &str) -> Result<(), Box<dyn Error>> {
    match mutation {
        "ordinal" => *field(step, "step_ordinal")? = string("00000001"),
        "ordinal_spelling" => *field(step, "step_ordinal")? = string("1"),
        "ordinal_type" => *field(step, "step_ordinal")? = Json::Number("0".into()),
        "incoming" => *field(step, "incoming_parameter_generation_id")? = string(&"a".repeat(64)),
        "outgoing_same" => {
            let incoming = field(step, "incoming_parameter_generation_id")?.clone();
            *field(step, "outgoing_parameter_generation_id")? = incoming;
        }
        "batch" => {
            *field(field(step, "input_artifact_identity")?, "sha256")? = string(&"a".repeat(64))
        }
        "batch_type" => *field(field(step, "input_artifact_identity")?, "sha256")? = Json::Null,
        _ => mutate_loss(step, mutation)?,
    }
    Ok(())
}

fn mutate_loss(step: &mut Json, mutation: &str) -> Result<(), Box<dyn Error>> {
    *field(step, "loss")? = match mutation {
        "loss_type" => string("0.5"),
        "loss_rounding" => Json::Number("0.1".into()),
        "loss_range" => Json::Number("1e+100".into()),
        _ => return Err("unknown report mutation".into()),
    };
    Ok(())
}
