//! Resident prediction through the shipped executable: K inputs, N forwards, the last one
//! published, and every invalid sequence refused before any model or input file is read.

use crate::fixture::{Fixture, binary32_pack};
use std::{error::Error, fs};

const CONTROL_SCHEMA: &str = "kamerton.forward-sequence-control/v1";

#[rstest::rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_publish_only_the_last_of_four_forwards_when_two_distinct_inputs_cycle(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: step 1 holds the ordinary fixture input (the oracle); step 0 differs in bytes and values.
    let fixture = sequence(bf16)?;
    let before = fixture.inputs.clone();
    fixture.write()?;
    // When: the process loads one generation and cycles K=2 inputs through N=4 forwards.
    let output = fixture.run()?;
    // Then: only the final prediction and the report publish, equal to the ordinary forward of step 1.
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        fixture.report().unwrap_or_default()
    );
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    assert_eq!(
        fs::read(fixture.root.join("outputs/output.tensorpack"))?,
        fixture.expected_output
    );
    assert_eq!(
        fixture.output_names()?,
        ["output.tensorpack", "report.json"]
    );
    for (role, bytes) in before {
        assert_eq!(
            fs::read(fixture.root.join(format!("{role}.tensorpack")))?,
            bytes
        );
    }
    Ok(())
}

#[rstest::rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_report_missing_files_as_input_failures_when_the_sequence_itself_is_valid(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a valid sequence whose weights and last input file are absent.
    let fixture = sequence(bf16)?;
    fixture.write()?;
    hide_sources(&fixture)?;
    // When: the process admits the sequence and authenticates its declared files.
    let output = fixture.run()?;
    // Then: the missing bytes are an I/O failure, and nothing is published.
    assert_eq!(output.status.code(), Some(4));
    assert!(fixture.output_names()?.is_empty());
    Ok(())
}

#[rstest::rstest]
#[case::gap_fp32(false, None)]
#[case::gap_bf16(true, None)]
#[case::count_below_inputs(true, Some(r#"{"forward_count":1,"schema":"SCHEMA"}"#))]
#[case::count_above_bound(true, Some(r#"{"forward_count":4097,"schema":"SCHEMA"}"#))]
#[case::foreign_schema(true, Some(r#"{"forward_count":4,"schema":"foreign"}"#))]
#[case::noncanonical(true, Some(r#"{ "forward_count":4,"schema":"SCHEMA"}"#))]
fn should_refuse_with_usage_before_reading_model_files_when_the_sequence_is_invalid(
    #[case] bf16: bool,
    #[case] control: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: an input gap or an invalid control, with the weights and an input file absent.
    let mut fixture = sequence(bf16)?;
    if let Some(control) = control {
        fixture.inputs.insert(
            "forward_sequence_control".into(),
            control.replace("SCHEMA", CONTROL_SCHEMA).into_bytes(),
        );
    } else {
        fixture.inputs.remove("step_00000000_input");
    }
    fixture.write()?;
    hide_sources(&fixture)?;
    // When: the process admits the roles and checks the control before reading numerical files.
    let output = fixture.run()?;
    // Then: the sequence's usage error wins over the missing files, and no prediction publishes.
    assert_eq!(output.status.code(), Some(2));
    assert!(
        fixture
            .report()?
            .contains("\"status\":\"usage_or_configuration_error\"")
    );
    assert_eq!(fixture.output_names()?, ["report.json"]);
    Ok(())
}

fn sequence(bf16: bool) -> Result<Fixture, Box<dyn Error>> {
    let mut fixture = Fixture::new(bf16, None)?;
    let final_input = fixture.inputs.remove("input").ok_or("input")?;
    fixture
        .inputs
        .insert("step_00000001_input".into(), final_input);
    fixture.inputs.insert(
        "step_00000000_input".into(),
        binary32_pack("input", &[2, 2], &[-2.0, 0.5, 0.25, -0.75])?,
    );
    fixture.inputs.insert(
        "forward_sequence_control".into(),
        format!(r#"{{"forward_count":4,"schema":"{CONTROL_SCHEMA}"}}"#).into_bytes(),
    );
    Ok(fixture)
}

fn hide_sources(fixture: &Fixture) -> Result<(), Box<dyn Error>> {
    for role in ["parameters", "step_00000001_input"] {
        fs::rename(
            fixture.root.join(format!("{role}.tensorpack")),
            fixture.root.join(format!("absent-{role}")),
        )?;
    }
    Ok(())
}
