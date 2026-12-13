//! Ordinary reset process authority, exact material/identity and complete report-last publication.

use crate::fixture::{Fixture, records};
use crate::reset_fixture::{assert_selected_parameters, new, run, text_field};
use crate::training_fixture::output;
use kamerton_cryptography::{Sha256, sha256_hex};
use kamerton_educational::configuration::neuron_reset_prng_identity;
use rstest::rstest;
use std::{error::Error, fs};

#[rstest]
#[case::fp32_adamw(false, false)]
#[case::bf16_adamw(true, false)]
#[case::fp32_hybrid(false, true)]
#[case::bf16_hybrid(true, true)]
fn should_publish_one_bound_reset_when_real_ordinary_initial_state_authenticates(
    #[case] bf16: bool,
    #[case] hybrid: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: actual ordinary init outputs and one request-local block/intermediate selection.
    let fixture = new(bf16, hybrid)?;
    let prior = fixture.inputs.clone();
    // When: the executable performs one reset with no invented producer/snapshot source context.
    let process = run(&fixture)?;
    // Then: only selected FP32 weight slices change and all five outputs share the actual event/state identity.
    assert_eq!(
        process.status.code(),
        Some(0),
        "{}",
        fixture.report().unwrap_or_default()
    );
    assert!(process.stdout.is_empty() && process.stderr.is_empty());
    assert_eq!(fixture.output_names()?.len(), 6);
    assert_selected_parameters(&fixture)?;
    assert_event_and_state(&fixture)?;
    for (role, bytes) in prior {
        assert_eq!(
            fs::read(fixture.root.join(format!("{role}.tensorpack")))?,
            bytes
        );
    }
    Ok(())
}

fn assert_event_and_state(fixture: &Fixture) -> Result<(), Box<dyn Error>> {
    let event = String::from_utf8(output(fixture, "neuron_reset_event")?)?;
    let report = fixture.report()?;
    let descriptor = String::from_utf8(output(fixture, "next_optimizer_state")?)?;
    let generation = text_field(&event, "post_parameter_generation_id")?;
    assert_eq!(
        text_field(&event, "action_identity_sha256")?,
        text_field(&report, "request_sha256")?
    );
    assert_eq!(
        generation,
        text_field(&descriptor, "parameter_generation_id")?
    );
    assert!(event.contains(neuron_reset_prng_identity()?));
    assert!(event.contains("\"policy_identity_sha256\":null"));
    assert!(event.contains("\"neuron_reset_generation\":1"));
    assert_eq!(
        text_field(&event, "initialization_event_identity_sha256")?,
        sha256_hex(&fixture.inputs["initialization_record"])
    );
    assert_eq!(
        text_field(&event, "post_neuron_reset_generation_ledger_sha256")?,
        sha256_hex(&output(fixture, "next_neuron_reset_ledger")?)
    );
    let omitted = event.replace(
        &format!(",\"post_parameter_generation_id\":\"{generation}\""),
        "",
    );
    assert!(!omitted.contains("post_parameter_generation_id"));
    let mut digest = Sha256::new();
    digest.update(b"kamerton:rust_educational:reset-transaction:1\0");
    digest.update(omitted.as_bytes());
    assert_eq!(generation, digest.finalize_hex());
    let state = records(&output(fixture, "next_optimizer_state_tensorpack")?)?;
    let count = state
        .iter()
        .find(|value| value.name().as_str() == "optimizer_state.update_count")
        .ok_or("count")?;
    assert_eq!(count.payload(), 0_u64.to_le_bytes());
    assert!(report.contains("\"snapshots\":[]"));
    assert!(report.contains("\"train_steps\":[]"));
    assert!(report.contains("\"update_evidence\":null"));
    assert!(report.contains("\"source_state_configuration_sha256\":\""));
    for role in &fixture.outputs {
        assert!(report.contains(&sha256_hex(&output(fixture, role)?)));
    }
    Ok(())
}

#[rstest]
#[case::missing_selection("missing_selection", 2)]
#[case::missing_initialization("missing_initialization", 2)]
#[case::missing_event("missing_event", 2)]
#[case::caller_event("caller_event", 2)]
#[case::batch_input("batch_input", 2)]
#[case::empty_selection("empty_selection", 2)]
#[case::duplicate_selection("duplicate_selection", 2)]
#[case::outside_model("outside_model", 2)]
#[case::leading_zero("leading_zero", 2)]
#[case::boolean_coordinate("boolean_coordinate", 2)]
#[case::extra_selection_field("extra_selection_field", 2)]
#[case::noncanonical_selection("noncanonical_selection", 4)]
#[case::malformed_selection("malformed_selection", 4)]
#[case::unexpected_history("unexpected_history", 2)]
#[case::null_optimizer("null_optimizer", 2)]
#[case::nonnull_workload("nonnull_workload", 2)]
#[case::malformed_state("malformed_state", 4)]
#[case::parameter_infinity("parameter_infinity", 3)]
#[case::producer("producer", 4)]
fn should_publish_no_partial_reset_when_selection_state_or_deferred_authority_refuses(
    #[case] mutation: &str,
    #[case] code: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: one initially valid reset with a single named adjacent defect or deferred producer role.
    let mut fixture = new(false, false)?;
    mutate(&mut fixture, mutation)?;
    // When: the actual process authenticates all declared sources and attempts its admitted reset route.
    let process = run(&fixture)?;
    // Then: only the truthful failure report is committed; no event, state or successful update evidence appears.
    assert_eq!(
        process.status.code(),
        Some(code),
        "{}",
        fixture.report().unwrap_or_default()
    );
    assert_eq!(fixture.output_names()?, ["report.json"]);
    assert!(fixture.report()?.contains("\"update_evidence\":null"));
    assert!(fixture.report()?.contains("\"snapshots\":[]"));
    Ok(())
}

fn mutate(fixture: &mut Fixture, mutation: &str) -> Result<(), Box<dyn Error>> {
    match mutation {
        "missing_selection" => {
            fixture.inputs.remove("reset_selection");
        }
        "missing_initialization" => {
            fixture.inputs.remove("initialization_record");
        }
        "missing_event" => fixture.outputs.retain(|role| role != "neuron_reset_event"),
        "caller_event" => {
            fixture
                .inputs
                .insert("neuron_reset_event".into(), b"{}".to_vec());
        }
        "batch_input" => {
            fixture.inputs.insert("input".into(), b"batch".to_vec());
        }
        "unexpected_history" => {
            fixture
                .inputs
                .insert("last_reset_event".into(), b"{}".to_vec());
        }
        "producer" => {
            fixture
                .inputs
                .insert("parameter_state_report".into(), b"{}".to_vec());
        }
        _ => mutate_selection_or_state(fixture, mutation)?,
    }
    Ok(())
}

fn mutate_selection_or_state(fixture: &mut Fixture, mutation: &str) -> Result<(), Box<dyn Error>> {
    let selection = String::from_utf8(fixture.inputs["reset_selection"].clone())?;
    if let Some(bytes) = selection_mutation(&selection, mutation) {
        fixture
            .inputs
            .insert("reset_selection".into(), bytes.into_bytes());
    } else {
        mutate_state(fixture, mutation)?;
    }
    Ok(())
}

fn selection_mutation(selection: &str, mutation: &str) -> Option<String> {
    match mutation {
        "empty_selection" => Some("{\"selected_coordinates\":[]}".to_owned()),
        "duplicate_selection" => Some(selection.replace(
            "}]}",
            "},{\"block_number\":\"1\",\"intermediate_index\":\"1\"}]}",
        )),
        "outside_model" => {
            Some(selection.replace("\"block_number\":\"1\"", "\"block_number\":\"2\""))
        }
        "leading_zero" => Some(selection.replace(
            "\"intermediate_index\":\"1\"",
            "\"intermediate_index\":\"01\"",
        )),
        "boolean_coordinate" => Some(selection.replace(
            "\"intermediate_index\":\"1\"",
            "\"intermediate_index\":true",
        )),
        "extra_selection_field" => {
            Some(selection.replace("{\"selected", "{\"policy\":null,\"selected"))
        }
        "noncanonical_selection" => Some(format!("{selection}\n")),
        "malformed_selection" => Some("[".to_owned()),
        _ => None,
    }
}

fn mutate_state(fixture: &mut Fixture, mutation: &str) -> Result<(), Box<dyn Error>> {
    match mutation {
        "null_optimizer" => {
            let source = crate::reset_fixture::configuration(fixture)?;
            let record = kamerton_educational::configuration::ConfigurationRecord::new(*source.model_configuration(), None, source.execution_configuration().clone(), None);
            fixture.configuration = String::from_utf8(kamerton_educational::configuration::serialize_configuration(&record)?)?;
        }
        "nonnull_workload" => fixture.configuration = fixture.configuration.replace("\"workload_configuration\":null", "\"workload_configuration\":{\"batch_size\":\"1\",\"loss_identity\":\"mean_squared_error\"}"),
        "malformed_state" => { fixture.inputs.insert("optimizer_state".into(), b"{}".to_vec()); }
        "parameter_infinity" => {
            let mut parameters = records(&fixture.inputs["parameters"])?;
            let old = &parameters[0];
            let mut payload = old.payload().to_vec();
            payload[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
            parameters[0] = kamerton_tensorpack::TensorRecord::new(old.name().clone(), old.data_type(), old.dimensions().to_vec(), payload)?;
            fixture.inputs.insert("parameters".into(), kamerton_tensorpack::encode_tensorpack(parameters)?);
        }
        _ => return Err("mutation".into()),
    }
    Ok(())
}

#[rstest]
#[case::parameters("next_parameters.tensorpack")]
#[case::state("next_optimizer_state.tensorpack")]
#[case::state_tensorpack("next_optimizer_state_tensorpack.tensorpack")]
#[case::ledger("next_neuron_reset_ledger.tensorpack")]
#[case::event("neuron_reset_event.tensorpack")]
#[case::report("report.json")]
fn should_keep_every_existing_byte_when_any_reset_destination_is_occupied(
    #[case] destination: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one occupied member of the exact five-output-plus-report transaction.
    let fixture = new(false, false)?;
    let path = fixture.root.join("outputs").join(destination);
    fs::write(&path, b"retained")?;
    // When: reset reaches the shared create-once publication boundary.
    let process = run(&fixture)?;
    // Then: no sibling artifact appears and the prior destination is never overwritten.
    assert_eq!(process.status.code(), Some(4));
    assert_eq!(fixture.output_names()?, [destination]);
    assert_eq!(fs::read(path)?, b"retained");
    Ok(())
}

#[test]
fn should_publish_nothing_when_reset_selection_content_does_not_authenticate()
-> Result<(), Box<dyn Error>> {
    // Given: a reset selection changed after its request-bound content identity was captured.
    let fixture = new(false, false)?;
    fixture.write()?;
    fs::write(
        fixture.root.join("request.json"),
        fixture
            .request()
            .replace("\"verb\":\"forward\"", "\"verb\":\"reset-neurons\""),
    )?;
    fs::write(fixture.root.join("reset_selection.tensorpack"), b"changed")?;
    // When: the process authenticates original declared bytes before any reset action.
    let process = crate::training_fixture::run_written_verb(&fixture, "reset-neurons", false)?;
    // Then: identity mismatch is I/O and no event, state or report is produced.
    assert_eq!(process.status.code(), Some(4));
    assert!(fixture.output_names()?.is_empty());
    Ok(())
}

#[rstest]
#[case::missing_producer(false, 2)]
#[case::authenticated_producer(true, 0)]
fn should_require_producer_authority_when_reset_resumes_later_state(
    #[case] report: bool,
    #[case] expected: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: actual produced reset state and its last event, not an initial state or caller-authored event.
    let first = new(false, false)?;
    assert_eq!(run(&first)?.status.code(), Some(0));
    let mut later = new(false, false)?;
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ] {
        later
            .inputs
            .insert(role.into(), output(&first, &format!("next_{role}"))?);
    }
    later.inputs.insert(
        "last_reset_event".into(),
        output(&first, "neuron_reset_event")?,
    );
    if report {
        later.inputs.insert(
            "parameter_state_report".into(),
            first.report()?.into_bytes(),
        );
    }
    // When: the next reset supplies or omits its actual parameter-state producer report.
    let process = run(&later)?;
    // Then: later authority is required and successful adoption permits exactly one new reset.
    assert_eq!(
        process.status.code(),
        Some(expected),
        "{}",
        later.report().unwrap_or_default()
    );
    if report {
        assert_eq!(later.output_names()?.len(), 6);
    } else {
        assert_eq!(later.output_names()?, ["report.json"]);
    }
    Ok(())
}

#[test]
fn should_not_replay_a_saved_event_when_current_initial_ledger_requires_no_history()
-> Result<(), Box<dyn Error>> {
    // Given: one actual produced event and an independently authenticated untouched initial state.
    let prior = new(false, false)?;
    assert_eq!(run(&prior)?.status.code(), Some(0));
    let mut initial = new(false, false)?;
    initial.inputs.insert(
        "last_reset_event".into(),
        output(&prior, "neuron_reset_event")?,
    );
    // When: the ordinary route joins incoming event presence to its actual empty ledger.
    let observed = run(&initial)?;
    // Then: valid saved bytes are not permission to replay a reset or replace initial lineage.
    assert_eq!(observed.status.code(), Some(2));
    assert_eq!(initial.output_names()?, ["report.json"]);
    assert!(initial.report()?.contains("last reset event presence"));
    Ok(())
}
