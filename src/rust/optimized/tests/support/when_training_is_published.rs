//! Actual ordinary host artifact chains and resident train, without peer-route judging.
use crate::fixture::{FINAL, Fixture, Result, graph_inputs, training_inputs};
use kamerton_host_runner::report_value::{array, field};
use rstest::rstest;

#[rstest]
#[case::portable_fp32_adamw(false, false)]
#[case::portable_fp32_hybrid(false, true)]
#[case::portable_bf16_adamw(true, false)]
#[case::portable_bf16_hybrid(true, true)]
fn should_publish_equivalent_native_step_and_phase_isolated_apply(
    #[case] bf16: bool,
    #[case] hybrid: bool,
) -> Result<()> {
    // Given: the same actual init authority and explicit empty freeze selection on one route.
    let fixture = Fixture::new(bf16, hybrid)?;
    let initial = fixture.initialize()?;
    let configuration = fixture.configuration(true)?;
    // When: train-step and independently captured backward/apply use the same phase inputs.
    let step = fixture.run(
        "step",
        "train-step",
        configuration.clone(),
        training_inputs(&initial)?,
        &[
            "output",
            "backward_output",
            "gradient_snapshot",
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
        ],
        None,
    )?;
    let backward = fixture.run(
        "backward",
        "backward",
        configuration.clone(),
        graph_inputs(&initial)?,
        &["backward_output", "gradient_snapshot"],
        None,
    )?;
    assert_eq!(step.code, Some(0), "{:?}", step.report);
    assert_eq!(backward.code, Some(0), "{:?}", backward.report);
    let mut inputs = initial.state_inputs()?;
    inputs.extend([
        ("gradient_snapshot", backward.output("gradient_snapshot")?),
        ("gradient_snapshot_report", backward.report_bytes),
        (
            "freeze_selection",
            br#"{"frozen_cohort_ordinals":[]}"#.to_vec(),
        ),
    ]);
    let apply = fixture.run(
        "apply",
        "apply-optimizer",
        configuration,
        inputs,
        &FINAL,
        None,
    )?;
    // Then: phase-isolated apply has identical native master/moment/ledger bytes, without rerunning graph.
    assert_eq!(apply.code, Some(0), "{:?}", apply.report);
    for role in FINAL {
        assert_eq!(step.output(role)?, apply.output(role)?, "{role}");
    }
    Ok(())
}

#[rstest]
fn should_publish_resident_train_and_explicit_reset_with_complete_state(
    #[values(false, true)] bf16: bool,
) -> Result<()> {
    // Given: real initial state and two explicitly numbered batches.
    let fixture = Fixture::new(bf16, false)?;
    let initial = fixture.initialize()?;
    let mut inputs = initial.state_inputs()?;
    inputs.push((
        "freeze_selection",
        br#"{"frozen_cohort_ordinals":[]}"#.to_vec(),
    ));
    let raw = graph_inputs(&initial)?;
    let input = raw
        .iter()
        .find_map(|(name, value)| (*name == "input").then(|| value.clone()))
        .ok_or("input")?;
    let target = raw
        .iter()
        .find_map(|(name, value)| (*name == "target").then(|| value.clone()))
        .ok_or("target")?;
    inputs.extend([
        ("step_00000000_input", input.clone()),
        ("step_00000000_target", target.clone()),
        ("step_00000001_input", input),
        ("step_00000001_target", target),
    ]);
    // When: train retains live state through both actual native updates.
    let train = fixture.run(
        "train",
        "train",
        fixture.configuration(true)?,
        inputs,
        &FINAL,
        None,
    )?;
    // Then: the report preserves ordered generation chaining and publishes final state once.
    assert_eq!(train.code, Some(0), "{:?}", train.report);
    let rows = array(field(field(&train.report, "provenance")?, "train_steps")?)?;
    assert_eq!(rows.len(), 2);
    assert_eq!(
        field(&rows[0], "outgoing_parameter_generation_id")?,
        field(&rows[1], "incoming_parameter_generation_id")?
    );
    let mut reset_inputs = initial.state_inputs()?;
    reset_inputs.push((
        "reset_selection",
        br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"1"}]}"#.to_vec(),
    ));
    let reset = fixture.run(
        "reset",
        "reset-neurons",
        fixture.configuration(false)?,
        reset_inputs,
        &[
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
            "neuron_reset_event",
        ],
        None,
    )?;
    assert_eq!(reset.code, Some(0), "{:?}", reset.report);
    assert_ne!(
        reset.output("next_parameters")?,
        initial.output("initial_parameters")?
    );
    for role in FINAL {
        assert!(!reset.output(role)?.is_empty());
    }
    assert!(!reset.output("neuron_reset_event")?.is_empty());
    Ok(())
}
