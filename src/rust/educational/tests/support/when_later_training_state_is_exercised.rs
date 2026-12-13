//! Actual ordinary processes resume compatible producer state without recreating initial authority.

use crate::fixture::Fixture;
use crate::training_fixture::{adopt_produced_state, output, run_verb};
use rstest::rstest;
use std::error::Error;

pub(crate) fn request(verb: &str, bf16: bool, hybrid: bool) -> Result<Fixture, Box<dyn Error>> {
    match verb {
        "train" => crate::train_fixture::new(bf16, hybrid, false, 2),
        "reset-neurons" => crate::reset_fixture::new(bf16, hybrid),
        "apply-optimizer" => {
            let case = crate::training_fixture::TrainingMatrixCase {
                bfloat16: bf16,
                hybrid,
                cross_entropy: false,
                freeze: crate::training_fixture::FreezeMode::Active,
            };
            Ok(crate::apply_cases::fixture(case, true)?.1)
        }
        _ => crate::training_fixture::new(bf16, hybrid, false),
    }
}

pub(crate) fn produce(verb: &str, bf16: bool, hybrid: bool) -> Result<Fixture, Box<dyn Error>> {
    let value = request(verb, bf16, hybrid)?;
    assert_eq!(
        run_verb(&value, verb, true)?.status.code(),
        Some(0),
        "{}",
        value.report()?
    );
    Ok(value)
}

fn generation(fixture: &Fixture, produced: bool) -> Result<String, Box<dyn Error>> {
    let bytes = if produced {
        output(fixture, "next_optimizer_state")?
    } else {
        fixture.inputs["optimizer_state"].clone()
    };
    Ok(
        crate::reset_fixture::text_field(&String::from_utf8(bytes)?, "parameter_generation_id")?
            .to_owned(),
    )
}

#[rstest]
#[case::fp32_adamw(false, false)]
#[case::bf16_adamw(true, false)]
#[case::fp32_hybrid(false, true)]
#[case::bf16_hybrid(true, true)]
fn should_adopt_all_four_producer_outputs_when_ordinary_state_consumers_resume(
    #[case] bf16: bool,
    #[case] hybrid: bool,
    #[values("train-step", "train", "apply-optimizer", "reset-neurons")] producer_verb: &str,
    #[values("train-step", "train", "reset-neurons")] consumer_verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a real successful producer and an independently initialized compatible request.
    let producer = produce(producer_verb, bf16, hybrid)?;
    let mut consumer = request(consumer_verb, bf16, hybrid)?;
    adopt_produced_state(&mut consumer, &producer)?;
    let incoming = generation(&producer, true)?;
    let descriptor_bytes = String::from_utf8(output(&producer, "next_optimizer_state")?)?;
    let configuration_sha256 =
        crate::reset_fixture::text_field(&descriptor_bytes, "configuration_sha256")?;
    consumer.outputs.reverse();
    // When: a separate ordinary process adopts current state rather than historical initial bytes.
    let result = run_verb(&consumer, consumer_verb, true)?;
    // Then: it advances the saved generation, retains the descriptor configuration and publishes every output.
    assert_eq!(result.status.code(), Some(0), "{}", consumer.report()?);
    assert_eq!(generation(&consumer, false)?, incoming);
    assert_ne!(generation(&consumer, true)?, incoming);
    assert_eq!(consumer.output_names()?.len(), consumer.outputs.len() + 1);
    assert!(consumer.report()?.contains(&format!(
        "\"source_state_configuration_sha256\":\"{configuration_sha256}\""
    )));
    assert_eq!(
        consumer.inputs["parameters"],
        output(&producer, "next_parameters")?
    );
    Ok(())
}

#[rstest]
#[case::fp32_adamw(false, false)]
#[case::bf16_adamw(true, false)]
#[case::fp32_hybrid(false, true)]
#[case::bf16_hybrid(true, true)]
fn should_retain_last_reset_history_when_updates_separate_two_real_resets(
    #[case] bf16: bool,
    #[case] hybrid: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a complete real reset, including its nonempty ledger and authenticated event.
    let mut previous = produce("reset-neurons", bf16, hybrid)?;
    let original_event = output(&previous, "neuron_reset_event")?;
    // When: train-step and train advance generations before a second explicit reset.
    for verb in ["train-step", "train", "reset-neurons"] {
        let mut next = request(verb, bf16, hybrid)?;
        adopt_produced_state(&mut next, &previous)?;
        assert_eq!(next.inputs["last_reset_event"], original_event);
        let result = run_verb(&next, verb, true)?;
        // Then: an update producer can carry saved reset history without replaying or replacing it.
        assert_eq!(result.status.code(), Some(0), "{}", next.report()?);
        if verb != "reset-neurons" {
            assert_eq!(
                output(&next, "next_neuron_reset_ledger")?,
                next.inputs["neuron_reset_ledger"]
            );
        }
        previous = next;
    }
    assert_ne!(output(&previous, "neuron_reset_event")?, original_event);
    assert!(
        String::from_utf8(output(&previous, "next_neuron_reset_ledger")?)?
            .contains("\"neuron_reset_generation\":2")
    );
    Ok(())
}

#[rstest]
#[case::fp32_adamw(false, false)]
#[case::bf16_adamw(true, false)]
#[case::fp32_hybrid(false, true)]
#[case::bf16_hybrid(true, true)]
fn should_match_uninterrupted_train_when_ordinary_process_restarts_after_each_step(
    #[case] bf16: bool,
    #[case] hybrid: bool,
    #[values(false, true)] frozen: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: identical original batches and freeze authority for composed and isolated execution.
    let mut initial_step = request("train-step", bf16, hybrid)?;
    let mut reference = crate::train_fixture::new(bf16, hybrid, false, 2)?;
    for role in ["input", "target"] {
        reference.inputs.insert(
            format!("step_00000001_{role}"),
            initial_step.inputs[role].clone(),
        );
    }
    if frozen {
        crate::train_fixture::freeze_all(&mut initial_step);
        crate::train_fixture::freeze_all(&mut reference);
    }
    assert_eq!(
        run_verb(&initial_step, "train-step", true)?.status.code(),
        Some(0)
    );
    let mut second = request("train-step", bf16, hybrid)?;
    adopt_produced_state(&mut second, &initial_step)?;
    second.inputs.insert(
        "freeze_selection".into(),
        initial_step.inputs["freeze_selection"].clone(),
    );
    // When: restart and uninterrupted train each execute their second transaction over identical sources.
    assert_eq!(
        run_verb(&second, "train-step", true)?.status.code(),
        Some(0),
        "{}",
        second.report()?
    );
    assert_eq!(run_verb(&reference, "train", true)?.status.code(), Some(0));
    // Then: all four final artifacts agree byte-for-byte, including distinct later frozen generations.
    for role in &reference.outputs {
        assert_eq!(output(&second, role)?, output(&reference, role)?, "{role}");
    }
    assert_ne!(generation(&initial_step, true)?, generation(&second, true)?);
    if frozen {
        assert_eq!(
            output(&second, "next_parameters")?,
            initial_step.inputs["parameters"]
        );
    }
    Ok(())
}

#[rstest]
fn should_refuse_unrelated_current_state_when_any_producer_output_content_differs(
    #[values(
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger"
    )]
    role: &str,
    #[values("train-step", "train", "reset-neurons")] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: actual changed state, with one member replaced by authentic historical initial bytes.
    let producer = produce(
        if role == "neuron_reset_ledger" {
            "reset-neurons"
        } else {
            "train-step"
        },
        false,
        false,
    )?;
    let mut consumer = request(verb, false, false)?;
    let initial = consumer.inputs[role].clone();
    adopt_produced_state(&mut consumer, &producer)?;
    consumer.inputs.insert(role.into(), initial);
    // When: the consumer joins all four current members to the successful producer report.
    let result = run_verb(&consumer, verb, true)?;
    // Then: even a well-formed member cannot be substituted; publication remains atomic.
    assert_eq!(result.status.code(), Some(2), "{}", consumer.report()?);
    assert!(
        consumer
            .report()?
            .contains("artifact content differs from authenticated producer output")
    );
    assert_eq!(consumer.output_names()?, ["report.json"]);
    Ok(())
}
