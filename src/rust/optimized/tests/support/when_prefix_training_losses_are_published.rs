//! Different positive ordinary train counts share actual prefixes, without engine clocks.

use crate::fixture::{FINAL, Fixture, Inputs, Result, Run, graph_inputs};
use kamerton_host_runner::report_value::{array, field};
use rstest::rstest;

fn inputs(initial: &Run, count: usize) -> Result<Inputs> {
    let raw = graph_inputs(initial)?;
    let input = raw
        .iter()
        .find(|(name, _)| *name == "input")
        .ok_or("input")?
        .1
        .clone();
    let target = raw
        .iter()
        .find(|(name, _)| *name == "target")
        .ok_or("target")?
        .1
        .clone();
    let mut inputs = initial.state_inputs()?;
    inputs.push((
        "freeze_selection",
        br#"{"frozen_cohort_ordinals":[]}"#.to_vec(),
    ));
    for (input_role, target_role) in [
        ("step_00000000_input", "step_00000000_target"),
        ("step_00000001_input", "step_00000001_target"),
        ("step_00000002_input", "step_00000002_target"),
        ("step_00000003_input", "step_00000003_target"),
    ]
    .into_iter()
    .take(count)
    {
        inputs.extend([(input_role, input.clone()), (target_role, target.clone())]);
    }
    Ok(inputs)
}

#[rstest]
fn should_publish_completed_prefix_losses_when_ordinary_training_counts_differ(
    #[values(false, true)] bf16: bool,
    #[values(false, true)] hybrid: bool,
) -> Result<()> {
    // Given: the same admitted BF16/FP32 state and data for positive multi-step ordinary invocations.
    let fixture = Fixture::new(bf16, hybrid)?;
    let initial = fixture.initialize()?;
    // When: both ordinary train processes perform every update on their predecessor state.
    let short = fixture.run(
        "short",
        "train",
        fixture.configuration(true)?,
        inputs(&initial, 2)?,
        &FINAL,
        None,
    )?;
    let long = fixture.run(
        "long",
        "train",
        fixture.configuration(true)?,
        inputs(&initial, 4)?,
        &FINAL,
        None,
    )?;
    // Then: actual loss/generation prefixes are identical and the long run advances beyond M.
    assert_eq!(short.code, Some(0), "{:?}", short.report);
    assert_eq!(long.code, Some(0), "{:?}", long.report);
    let rows = |run: &Run| -> Result<Vec<kamerton_contracts::v1::ProtocolJsonValue>> {
        Ok(array(field(field(&run.report, "provenance")?, "train_steps")?)?.to_vec())
    };
    let short_rows = rows(&short)?;
    let long_rows = rows(&long)?;
    assert_eq!(short_rows.len(), 2);
    assert_eq!(long_rows.len(), 4);
    assert_eq!(short_rows, long_rows[..2]);
    assert_eq!(
        field(&short_rows[1], "outgoing_parameter_generation_id")?,
        field(&long_rows[2], "incoming_parameter_generation_id")?
    );
    assert_ne!(
        short.output("next_parameters")?,
        long.output("next_parameters")?
    );
    Ok(())
}
