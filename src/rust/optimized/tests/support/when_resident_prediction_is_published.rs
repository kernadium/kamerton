//! Actual bounded-forward process path and control-before-materialization refusals.

use crate::fixture::{Fixture, Result, pack};
use kamerton_host_runner::report_value::{array, field};
use rstest::rstest;

#[rstest]
fn should_publish_actual_final_prefix_when_resident_input_cycles_repeat(
    #[values(false, true)] bf16: bool,
    #[values(4, 5)] count: usize,
) -> Result<()> {
    // Given: one initialized weight generation and K=2 distinct raw input artifacts.
    let fixture = Fixture::new(bf16, false)?;
    let initial = fixture.initialize()?;
    let inputs = [
        pack("input", &[0.25, -0.5, 0.75, 1.0])?,
        pack("input", &[-0.5, 0.75, 1.0, -0.25])?,
    ];
    let control = format!(
        "{{\"forward_count\":{count},\"schema\":\"kamerton.forward-sequence-control/v1\"}}"
    )
    .into_bytes();
    // When: the ordinary CLI executes N forwards and publishes only the actual final one.
    let sequence = fixture.run(
        "sequence",
        "forward",
        fixture.prediction_configuration()?,
        vec![
            ("parameters", initial.output("initial_parameters")?),
            ("forward_sequence_control", control),
            ("step_00000001_input", inputs[1].clone()),
            ("step_00000000_input", inputs[0].clone()),
        ],
        &["output"],
        None,
    )?;
    let ordinary = fixture.run(
        "ordinary",
        "forward",
        fixture.prediction_configuration()?,
        vec![
            ("parameters", initial.output("initial_parameters")?),
            ("input", inputs[(count - 1) % 2].clone()),
        ],
        &["output"],
        None,
    )?;
    // Then: exact final-prefix output agrees, no loss/cache/train authority is published.
    assert_eq!(sequence.code, Some(0), "{:?}", sequence.report);
    assert_eq!(ordinary.code, Some(0), "{:?}", ordinary.report);
    assert_eq!(sequence.output("output")?, ordinary.output("output")?);
    assert_eq!(array(field(&sequence.report, "outputs")?)?.len(), 1);
    let evidence = field(&sequence.report, "provenance")?;
    assert!(array(field(evidence, "snapshots")?)?.is_empty());
    assert!(array(field(evidence, "train_steps")?)?.is_empty());
    Ok(())
}

#[test]
fn should_refuse_bad_count_before_tensor_decode_when_model_and_data_are_invalid() -> Result<()> {
    // Given: authenticated but invalid TensorPacks and a canonical out-of-bound work control.
    let fixture = Fixture::new(true, false)?;
    let inputs = vec![
        ("parameters", vec![0]),
        ("step_00000000_input", vec![1]),
        (
            "forward_sequence_control",
            br#"{"forward_count":4097,"schema":"kamerton.forward-sequence-control/v1"}"#.to_vec(),
        ),
    ];
    // When: the ordinary process admits the work control before model/data materialization.
    let capture = fixture.run(
        "bad_count",
        "forward",
        fixture.prediction_configuration()?,
        inputs,
        &["output"],
        None,
    )?;
    // Then: usage exit2 wins over the TensorPack format failure that would occur after admission.
    assert_eq!(capture.code, Some(2), "{:?}", capture.report);
    capture.only_report()?;
    Ok(())
}

#[test]
fn should_refuse_work_control_before_attempting_to_read_absent_numerical_files() -> Result<()> {
    use std::{fs, process::Command};
    // Given: a complete request whose control is invalid and whose numerical files are absent.
    let fixture = Fixture::new(true, false)?;
    let capture = fixture.run(
        "missing_numerical",
        "forward",
        fixture.prediction_configuration()?,
        vec![
            ("parameters", vec![0]),
            ("step_00000000_input", vec![1]),
            (
                "forward_sequence_control",
                br#"{"forward_count":4097,"schema":"kamerton.forward-sequence-control/v1"}"#
                    .to_vec(),
            ),
        ],
        &["output"],
        None,
    )?;
    for name in ["parameters", "step_00000000_input"] {
        fs::rename(
            capture.root.join(name),
            capture.root.join(format!("absent-{name}")),
        )?;
    }
    // When: the real executable replays the request with a fresh report target.
    let output = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_optimized"))
        .args(["forward", "--request"])
        .arg(capture.root.join("request.json"))
        .arg("--report")
        .arg(capture.root.join("outputs/preflight-report.json"))
        .output()?;
    // Then: removing the runner's preflight changes this usage result to missing-file I/O.
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    assert!(!capture.root.join("outputs/output").exists());
    Ok(())
}
