//! Actual update/reset reports provide later graph authority without re-fingerprinting generations.

use crate::fixture::Fixture;
use crate::training_fixture::{new, output, run, run_verb};
use rstest::rstest;
use std::error::Error;

pub(crate) fn fixture(
    bf16: bool,
    frozen: bool,
    reset: bool,
) -> Result<(Fixture, Fixture), Box<dyn Error>> {
    let mut producer = if reset {
        crate::reset_fixture::new(bf16, false)?
    } else {
        new(bf16, false, false)?
    };
    if frozen {
        crate::train_fixture::freeze_all(&mut producer);
    }
    let process = if reset {
        crate::reset_fixture::run(&producer)?
    } else {
        run(&producer, true)?
    };
    assert_eq!(process.status.code(), Some(0), "{}", producer.report()?);
    let mut consumer = new(bf16, false, false)?;
    consumer
        .inputs
        .retain(|role, _| ["parameters", "input", "target"].contains(&role.as_str()));
    consumer
        .inputs
        .insert("parameters".into(), output(&producer, "next_parameters")?);
    consumer.inputs.insert(
        "parameter_state_report".into(),
        producer.report()?.into_bytes(),
    );
    if reset {
        consumer.inputs.insert(
            "last_reset_event".into(),
            output(&producer, "neuron_reset_event")?,
        );
    }
    consumer.outputs = ["backward_output", "gradient_snapshot"]
        .map(str::to_owned)
        .to_vec();
    Ok((producer, consumer))
}

fn assert_adopted_generation(
    producer: &Fixture,
    consumer: &Fixture,
    process: &std::process::Output,
) -> Result<(), Box<dyn Error>> {
    let descriptor = String::from_utf8(output(producer, "next_optimizer_state")?)?;
    let generation = crate::reset_fixture::text_field(&descriptor, "parameter_generation_id")?;
    let report = consumer.report()?;
    assert_eq!(process.status.code(), Some(0), "{report}");
    assert!(report.contains(&format!("\"parameter_generation_id\":\"{generation}\"")));
    Ok(())
}

#[rstest]
#[case::update(false, false)]
#[case::frozen(true, false)]
#[case::reset(false, true)]
fn should_adopt_later_generation_when_backward_receives_real_state_producer(
    #[values(false, true)] bfloat16: bool,
    #[case] frozen: bool,
    #[case] reset: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: actual ordinary update/reset state, whose generation is not its byte fingerprint.
    let (producer, mut consumer) = fixture(bfloat16, frozen, reset)?;
    consumer.outputs.reverse();
    // When: backward authenticates the producer and executes over its adopted native generation.
    let process = run_verb(&consumer, "backward", true)?;
    // Then: persisted gradient evidence retains the producer generation, including unchanged frozen bytes.
    assert_adopted_generation(&producer, &consumer, &process)?;
    assert_eq!(consumer.output_names()?.len(), 3);
    Ok(())
}

#[rstest]
#[case::update(false)]
#[case::reset(true)]
fn should_preserve_prediction_when_forward_adopts_historical_parameter_authority(
    #[case] reset: bool,
    #[values(false, true)] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: identical later parameter bytes with and without their explicit producer lineage.
    let (_, mut consumer) = fixture(bf16, false, reset)?;
    consumer.outputs = ["loss", "output"].map(str::to_owned).to_vec();
    let mut bare = new(bf16, false, false)?;
    bare.inputs = consumer.inputs.clone();
    bare.inputs.remove("parameter_state_report");
    bare.inputs.remove("last_reset_event");
    bare.outputs = consumer.outputs.clone();
    // When: both forward requests run the same ordinary prediction path.
    let process = run_verb(&consumer, "forward", false)?;
    assert_eq!(run_verb(&bare, "forward", false)?.status.code(), Some(0));
    // Then: lineage adoption changes no numerical output and needs no initial-state shortcut.
    assert_eq!(process.status.code(), Some(0), "{}", consumer.report()?);
    for role in ["output", "loss"] {
        assert_eq!(output(&consumer, role)?, output(&bare, role)?);
    }
    Ok(())
}

#[rstest]
#[case::train("train")]
#[case::apply("apply-optimizer")]
fn should_adopt_generation_when_other_update_routes_supply_real_reports(
    #[case] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: an actual multistep train or isolated apply producer, not a renamed train-step report.
    let producer = if verb == "train" {
        let value = crate::train_fixture::new(false, false, false, 2)?;
        assert_eq!(
            crate::train_fixture::run(&value, false)?.status.code(),
            Some(0)
        );
        value
    } else {
        let (_, value) = crate::apply_cases::fixture(
            crate::training_fixture::training_case::BINARY32_ADAMW,
            false,
        )?;
        assert_eq!(run_verb(&value, verb, false)?.status.code(), Some(0));
        value
    };
    let (_, mut consumer) = fixture(false, false, false)?;
    consumer
        .inputs
        .insert("parameters".into(), output(&producer, "next_parameters")?);
    consumer.inputs.insert(
        "parameter_state_report".into(),
        producer.report()?.into_bytes(),
    );
    // When: ordinary backward joins the producer's complete update evidence and retained step chain.
    let process = run_verb(&consumer, "backward", true)?;
    // Then: the exact final generation, not initial/fingerprint authority, reaches gradient evidence.
    assert_adopted_generation(&producer, &consumer, &process)
}

#[rstest]
#[case::stale_parameters("stale_parameters", false, 2)]
#[case::malformed_report("malformed_report", false, 4)]
#[case::missing_event("missing_event", true, 2)]
#[case::mismatched_event("malformed_event", true, 2)]
#[case::unrelated_event("unrelated_event", false, 2)]
fn should_refuse_before_outputs_when_parameter_authority_is_invalid(
    #[case] mutation: &str,
    #[case] reset: bool,
    #[case] code: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: one otherwise-valid later graph request carrying an invalid authority join.
    let (producer, mut consumer) = fixture(false, false, reset)?;
    match mutation {
        "stale_parameters" => {
            consumer
                .inputs
                .insert("parameters".into(), producer.inputs["parameters"].clone());
        }
        "malformed_report" => {
            consumer
                .inputs
                .insert("parameter_state_report".into(), b"{}".to_vec());
        }
        "missing_event" => {
            consumer.inputs.remove("last_reset_event");
        }
        "malformed_event" => {
            consumer
                .inputs
                .insert("last_reset_event".into(), b"{}".to_vec());
        }
        "unrelated_event" => {
            consumer
                .inputs
                .insert("last_reset_event".into(), b"{}".to_vec());
        }
        _ => return Err("unknown mutation".into()),
    }
    // When: ordinary backward admits producer authority before graph work.
    let process = run_verb(&consumer, "backward", true)?;
    // Then: there is no fallback to fingerprint capture and no partial numerical output.
    assert_eq!(process.status.code(), Some(code), "{}", consumer.report()?);
    assert_eq!(consumer.output_names()?, vec!["report.json"]);
    Ok(())
}
