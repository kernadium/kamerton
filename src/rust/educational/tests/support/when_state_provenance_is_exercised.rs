//! Closed provenance and generation joins survive successful and failed ordinary state consumers.

use crate::later_state_cases::{produce, request};
use crate::report_mutation::{artifact, bind, field, initial_element, string};
use crate::source_context::parse_json;
use crate::training_fixture::{adopt_produced_state, output, run_verb};
use kamerton_contracts::v1::{ProtocolJsonValue as Json, canonicalize_protocol_json};
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::selection(false)]
#[case::malformed_descriptor(true)]
fn should_report_only_authenticated_source_configuration_when_state_execution_fails(
    #[case] malformed: bool,
    #[values("train-step", "train", "reset-neurons", "apply-optimizer")] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a valid state request with malformed selection, or an unauthenticatable descriptor.
    let mut consumer = request(verb, false, false)?;
    if malformed {
        consumer
            .inputs
            .insert("optimizer_state".into(), b"{}".to_vec());
    } else {
        consumer.inputs.insert(
            if verb == "reset-neurons" {
                "reset_selection"
            } else {
                "freeze_selection"
            }
            .into(),
            b"{}".to_vec(),
        );
    }
    // When: execution refuses after input content authentication.
    let result = run_verb(&consumer, verb, true)?;
    // Then: all five fields remain closed and the source configuration is never replaced by the request.
    assert_eq!(
        result.status.code(),
        Some(if malformed { 4 } else { 2 }),
        "{}",
        consumer.report()?
    );
    let mut report = parse_json(consumer.report()?.as_bytes())?;
    let provenance = field(&mut report, "provenance")?;
    assert_eq!(provenance.object_members().ok_or("provenance")?.len(), 5);
    assert_eq!(
        field(provenance, "source_state_configuration_sha256")?,
        &Json::Null
    );
    assert_eq!(field(provenance, "update_evidence")?, &Json::Null);
    assert_eq!(field(provenance, "selftest")?, &Json::Null);
    assert_eq!(field(provenance, "snapshots")?, &Json::Array(Box::new([])));
    assert_eq!(
        field(provenance, "train_steps")?,
        &Json::Array(Box::new([]))
    );
    assert_eq!(consumer.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
#[case::changed_compatible_learning_rate(false)]
#[case::incompatible_beta(true)]
fn should_retain_source_configuration_only_when_optimizer_compatibility_is_admitted(
    #[case] incompatible: bool,
    #[values("train-step", "train", "reset-neurons")] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: real later state with a request changing a live knob or an incompatible state parameter.
    let producer = produce("train-step", false, false)?;
    let mut consumer = request(verb, false, false)?;
    adopt_produced_state(&mut consumer, &producer)?;
    change_configuration(&mut consumer, incompatible)?;
    let descriptor = String::from_utf8(consumer.inputs["optimizer_state"].clone())?;
    let configuration_sha256 =
        crate::reset_fixture::text_field(&descriptor, "configuration_sha256")?;
    // When: source compatibility is checked independently from current full configuration identity.
    let result = run_verb(&consumer, verb, true)?;
    // Then: compatible continuation retains its source; failed authority admission retains none.
    assert_eq!(
        result.status.code(),
        Some(if incompatible { 2 } else { 0 }),
        "{}",
        consumer.report()?
    );
    let expected = if incompatible {
        "null".to_owned()
    } else {
        format!("\"{configuration_sha256}\"")
    };
    assert!(
        consumer
            .report()?
            .contains(&format!("\"source_state_configuration_sha256\":{expected}"))
    );
    if incompatible {
        assert!(consumer.report()?.contains("beta_one"));
        assert_eq!(consumer.output_names()?, ["report.json"]);
    }
    Ok(())
}

fn change_configuration(
    consumer: &mut crate::fixture::Fixture,
    incompatible: bool,
) -> Result<(), Box<dyn Error>> {
    use kamerton_educational::configuration::{
        ConfigurationRecord, OptimizerConfiguration, serialize_configuration,
    };
    let configuration = crate::reset_fixture::configuration(consumer)?;
    let optimizer = configuration.optimizer_configuration().ok_or("optimizer")?;
    let changed = OptimizerConfiguration::new(
        optimizer.optimizer_variant(),
        if incompatible {
            f64::from(optimizer.learning_rate())
        } else {
            0.02
        },
        if incompatible {
            0.8
        } else {
            f64::from(optimizer.beta_one())
        },
        f64::from(optimizer.beta_two()),
        f64::from(optimizer.optimizer_epsilon()),
        f64::from(optimizer.weight_decay()),
    )?;
    let record = ConfigurationRecord::new(
        *configuration.model_configuration(),
        Some(changed),
        configuration.execution_configuration().clone(),
        configuration.workload_configuration().copied(),
    );
    consumer.configuration = String::from_utf8(serialize_configuration(&record)?)?;
    Ok(())
}

#[rstest]
#[case::generation("generation", "parameter generation")]
#[case::lineage("lineage", "lineage")]
#[case::incompatible_beta("beta", "beta_one")]
#[case::selection_precedence("selection", "freeze selection fields differ")]
fn should_withhold_apply_source_configuration_until_all_state_joins_succeed(
    #[case] mutation: &str,
    #[case] reason: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a real backward producer and one contradictory state authority.
    let mut consumer = request("apply-optimizer", false, false)?;
    let mut descriptor = parse_json(&consumer.inputs["optimizer_state"])?;
    match mutation {
        "generation" => {
            *field(&mut descriptor, "parameter_generation_id")? = string(&"a".repeat(64))
        }
        "lineage" => {
            let mut ledger = parse_json(&consumer.inputs["neuron_reset_ledger"])?;
            *field(&mut ledger, "initialization_event_identity_sha256")? = string(&"a".repeat(64));
            let payload = canonicalize_protocol_json(&ledger)?;
            bind(
                field(&mut descriptor, "neuron_reset_generation_ledger")?,
                &payload,
            )?;
            consumer
                .inputs
                .insert("neuron_reset_ledger".into(), payload);
        }
        "beta" => {
            let original = kamerton_cryptography::sha256_hex(consumer.configuration.as_bytes());
            change_configuration(&mut consumer, true)?;
            let changed = kamerton_cryptography::sha256_hex(consumer.configuration.as_bytes());
            let report = String::from_utf8(consumer.inputs["gradient_snapshot_report"].clone())?;
            assert!(report.contains(&original));
            consumer.inputs.insert(
                "gradient_snapshot_report".into(),
                report.replace(&original, &changed).into_bytes(),
            );
        }
        "selection" => {
            consumer
                .inputs
                .insert("freeze_selection".into(), b"{}".to_vec());
            descriptor = Json::Object(Box::new([]));
        }
        _ => return Err("unknown state mutation".into()),
    }
    consumer.inputs.insert(
        "optimizer_state".into(),
        canonicalize_protocol_json(&descriptor)?,
    );
    // When: apply admits selection before state, then joins generation, lineage and compatibility.
    let result = run_verb(&consumer, "apply-optimizer", false)?;
    // Then: no partially authenticated source is published; selection also wins over invalid state.
    crate::training_fixture::assert_refusal_report(&consumer, &result, 2, reason)?;
    assert!(
        consumer
            .report()?
            .contains("\"source_state_configuration_sha256\":null")
    );
    Ok(())
}

fn run_with_report(
    consumer: &mut crate::fixture::Fixture,
    verb: &str,
    report: &Json,
) -> Result<std::process::Output, Box<dyn Error>> {
    consumer.inputs.insert(
        "parameter_state_report".into(),
        canonicalize_protocol_json(report)?,
    );
    run_verb(consumer, verb, true)
}

#[rstest]
fn should_refuse_report_generation_when_authenticated_descriptor_has_another_generation(
    #[values("train-step", "train", "reset-neurons")] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: exact producer output identities but a forged opaque generation in update evidence.
    let producer = produce("train-step", false, false)?;
    let mut consumer = request(verb, false, false)?;
    adopt_produced_state(&mut consumer, &producer)?;
    let mut report = parse_json(&consumer.inputs["parameter_state_report"])?;
    let after = field(
        field(field(&mut report, "provenance")?, "update_evidence")?,
        "after",
    )?;
    *field(after, "parameter_generation_id")? = string(&"a".repeat(64));
    // When: the report-derived generation is joined to the independently authenticated descriptor.
    let result = run_with_report(&mut consumer, verb, &report)?;
    // Then: parameter fingerprint equality cannot replace the descriptor-generation check.
    crate::training_fixture::assert_refusal_report(&consumer, &result, 2, "parameter generation")
}

#[rstest]
fn should_refuse_superseded_reset_event_when_current_report_has_later_ledger_authority(
    #[values("train-step", "train", "reset-neurons")] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: two actual resets of one coordinate, and a well-formed but superseded earlier event.
    let earlier_reset = produce("reset-neurons", false, false)?;
    let mut second_reset = request("reset-neurons", false, false)?;
    adopt_produced_state(&mut second_reset, &earlier_reset)?;
    assert_eq!(
        run_verb(&second_reset, "reset-neurons", true)?
            .status
            .code(),
        Some(0)
    );
    let mut consumer = request(verb, false, false)?;
    adopt_produced_state(&mut consumer, &second_reset)?;
    let event = output(&earlier_reset, "neuron_reset_event")?;
    let mut report = parse_json(&consumer.inputs["parameter_state_report"])?;
    bind(
        artifact(&mut report, "outputs", "neuron_reset_event")?,
        &event,
    )?;
    consumer.inputs.insert("last_reset_event".into(), event);
    // When: event bytes and report reference agree but the event post-ledger belongs to the earlier reset.
    let result = run_with_report(&mut consumer, verb, &report)?;
    // Then: reset history is not replayed or silently relabeled as current.
    crate::training_fixture::assert_refusal_report(
        &consumer,
        &result,
        2,
        "reset producer post-ledger identity differs",
    )
}

#[test]
fn should_preserve_adopted_graph_generation_when_backward_publishes_its_snapshot()
-> Result<(), Box<dyn Error>> {
    // Given: actual later training parameters and their producer, with no exported cache involved.
    let (producer, consumer) = crate::parameter_state_cases::fixture(false, true, false)?;
    let descriptor = String::from_utf8(output(&producer, "next_optimizer_state")?)?;
    let generation = crate::reset_fixture::text_field(&descriptor, "parameter_generation_id")?;
    // When: ordinary backward binds the adopted generation to a private same-pass computation.
    assert_eq!(
        run_verb(&consumer, "backward", true)?.status.code(),
        Some(0)
    );
    let mut report = parse_json(consumer.report()?.as_bytes())?;
    let snapshot = initial_element(field(field(&mut report, "provenance")?, "snapshots")?)?;
    // Then: the original generation and independently computed byte fingerprint remain distinct.
    assert_eq!(
        field(snapshot, "parameter_generation_id")?,
        &string(generation)
    );
    assert_ne!(
        field(snapshot, "parameter_fingerprint_sha256")?,
        &string(generation)
    );
    Ok(())
}

#[rstest]
fn should_retain_source_configuration_when_numerical_execution_fails_after_complete_admission(
    #[values("train-step", "train")] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a fully compatible state authority followed by finite input that overflows strict math.
    let mut consumer = request(verb, false, false)?;
    let descriptor = String::from_utf8(consumer.inputs["optimizer_state"].clone())?;
    let configuration = crate::reset_fixture::text_field(&descriptor, "configuration_sha256")?;
    let role = if verb == "train" {
        "step_00000000_input"
    } else {
        "input"
    };
    let mut records = crate::records(&consumer.inputs[role])?;
    let record = records.pop().ok_or("input record")?;
    let mut payload = record.payload().to_vec();
    payload[..4].copy_from_slice(&f32::MAX.to_le_bytes());
    records.push(kamerton_tensorpack::TensorRecord::new(
        record.name().clone(),
        record.data_type(),
        record.dimensions().to_vec(),
        payload,
    )?);
    consumer
        .inputs
        .insert(role.into(), crate::encode_tensorpack(records)?);
    // When: the native calculation fails only after state, selection, and input admission.
    let result = run_verb(&consumer, verb, true)?;
    // Then: the authenticated source remains attached to the atomic failure report.
    assert_eq!(result.status.code(), Some(3), "{}", consumer.report()?);
    assert!(consumer.report()?.contains(&format!(
        "\"source_state_configuration_sha256\":\"{configuration}\""
    )));
    assert_eq!(consumer.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
fn should_continue_later_state_when_apply_consumes_independent_backward_report(
    #[values(false, true)] bf16: bool,
    #[values(false, true)] hybrid: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: actual later state, a graph-only consumer and the corresponding continued train-step.
    let producer = produce("train-step", bf16, hybrid)?;
    let mut monolithic = request("train-step", bf16, hybrid)?;
    adopt_produced_state(&mut monolithic, &producer)?;
    let mut backward = request("train-step", bf16, hybrid)?;
    adopt_produced_state(&mut backward, &producer)?;
    backward.inputs.retain(|role, _| {
        ["parameters", "input", "target", "parameter_state_report"].contains(&role.as_str())
    });
    backward.outputs = vec!["gradient_snapshot".into(), "backward_output".into()];
    assert_eq!(
        run_verb(&backward, "backward", true)?.status.code(),
        Some(0),
        "{}",
        backward.report()?
    );
    let mut consumer = request("train-step", bf16, hybrid)?;
    adopt_produced_state(&mut consumer, &producer)?;
    consumer.inputs.remove("parameter_state_report");
    consumer.inputs.remove("input");
    consumer.inputs.remove("target");
    consumer.inputs.insert(
        "gradient_snapshot".into(),
        output(&backward, "gradient_snapshot")?,
    );
    consumer.inputs.insert(
        "gradient_snapshot_report".into(),
        backward.report()?.into_bytes(),
    );
    consumer.outputs = [
        "next_neuron_reset_ledger",
        "next_optimizer_state_tensorpack",
        "next_optimizer_state",
        "next_parameters",
    ]
    .map(str::to_owned)
    .to_vec();
    // When: the independent optimizer adopts the backward snapshot's authenticated later generation.
    assert_eq!(
        run_verb(&consumer, "apply-optimizer", false)?.status.code(),
        Some(0),
        "{}",
        consumer.report()?
    );
    assert_eq!(
        run_verb(&monolithic, "train-step", true)?.status.code(),
        Some(0),
        "{}",
        monolithic.report()?
    );
    // Then: the composed and monolithic next-state artifacts agree exactly.
    for role in &consumer.outputs {
        assert_eq!(
            output(&consumer, role)?,
            output(&monolithic, role)?,
            "{role}"
        );
    }
    Ok(())
}
