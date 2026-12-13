//! Resident prediction on each HIP route: only the last of N forwards publishes, and it equals an
//! ordinary forward of the same input on the same route. These rows need the graphics card.

use kamerton_contracts::v1::{canonicalize_protocol_json, parse_json};
use kamerton_runner_support::ordinary_session::pipe_test_support::{
    SessionCase, assert_closed_response, assert_completed_prefix, assert_terminal_refusal,
    assert_uneven_prefix,
};
use std::error::Error;
use std::path::Path;

use super::forward_cases::with_first_value;
use super::graph_fixture::{GOLDEN_BF16_GRAPH_CASES, GOLDEN_GRAPH_CASES, GraphFixture};

#[rstest::rstest]
#[case::fp32_odd(false, 3)]
#[case::fp32_even(false, 4)]
#[case::bf16_odd(true, 3)]
#[case::bf16_even(true, 4)]
fn should_publish_only_the_actual_final_prediction_when_resident_inputs_cycle(
    #[case] bfloat16: bool,
    #[case] count: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: two distinct source batches and an ordinary final-input call on the same HIP route.
    let (sequence, ordinary) = fixtures(bfloat16, count)?;
    assert_ne!(
        sequence.input("step_00000000_input")?,
        sequence.input("step_00000001_input")?
    );
    // When: the public adapter cycles one loaded generation and the ordinary call runs separately.
    let observed = sequence.run("forward")?;
    let expected = ordinary.run("forward")?;
    // Then: only the completed prefix's last prediction publishes, with exact same-route bytes.
    assert_eq!(
        observed.status.code(),
        Some(0),
        "{}",
        sequence.directory.report()?
    );
    assert_eq!(
        expected.status.code(),
        Some(0),
        "{}",
        ordinary.directory.report()?
    );
    assert!(observed.stdout.is_empty() && observed.stderr.is_empty());
    let output = sequence.output("output")?;
    assert_eq!(output, ordinary.output("output")?);
    assert_eq!(
        sequence.output_names()?,
        ["output.tensorpack", "report.json"]
    );
    let report = sequence.directory.report()?;
    assert!(report.contains("\"status\":\"success\""));
    assert!(report.contains(&kamerton_cryptography::sha256_hex(&output)));
    assert!(report.contains("\"snapshots\":[]"));
    Ok(())
}

fn fixtures(bfloat16: bool, count: usize) -> Result<(GraphFixture, GraphFixture), Box<dyn Error>> {
    let case = if bfloat16 {
        &GOLDEN_BF16_GRAPH_CASES[0]
    } else {
        &GOLDEN_GRAPH_CASES[0]
    };
    let mut sequence = GraphFixture::forward(case, false)?;
    let mut ordinary = GraphFixture::forward(case, false)?;
    // These are distinct finite inputs, not reference-produced expected predictions.
    with_first_value(&mut sequence, "input", -2.0)?;
    let first = sequence.input("input")?.to_vec();
    let second = ordinary.input("input")?.to_vec();
    if (count - 1).is_multiple_of(2) {
        ordinary.set_input("input", first.clone());
    }
    sequence.inputs.retain(|(role, _)| role != "input");
    sequence.set_input("step_00000000_input", first);
    sequence.set_input("step_00000001_input", second);
    sequence.set_input(
        "forward_sequence_control",
        format!(
            "{{\"forward_count\":{count},\"schema\":\"kamerton.forward-sequence-control/v1\"}}"
        )
        .into_bytes(),
    );
    Ok((sequence, ordinary))
}

const COMPILED_SOURCE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/source-binding.json"));

fn session_case(root: &Path) -> SessionCase<'_> {
    SessionCase {
        verb: "forward",
        binary: Path::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_cubecl")),
        root,
        source: COMPILED_SOURCE,
        output: Path::new("outputs/output.tensorpack"),
        report: Path::new("outputs/report.json"),
    }
}

fn session_fixture(
    bfloat16: bool,
    count: usize,
) -> Result<(GraphFixture, GraphFixture), Box<dyn Error>> {
    let (mut session, ordinary) = fixtures(bfloat16, count)?;
    session.set_input(
        "step_00000002_input",
        session.input("step_00000001_input")?.to_vec(),
    );
    with_first_value(&mut session, "step_00000002_input", 3.25)?;
    let request =
        canonicalize_protocol_json(&parse_json(session.prepare_request("forward")?.as_bytes())?)?;
    session.directory.write("request.json", &request)?;
    Ok((session, ordinary))
}

#[rstest::rstest]
#[case::binary32(false)]
#[case::bfloat16(true)]
fn should_preserve_absolute_input_cursor_when_hip_session_runs_short_uneven_prefixes(
    #[case] bfloat16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: the same HIP route and loaded weights for K=3/N=7 and the ordinary final input.
    let (session, ordinary) = session_fixture(bfloat16, 7)?;
    let output = ordinary.run("forward")?;
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let root = session.directory.path("");
    // When: the shared real-pipe control sends uneven prefixes to the actual HIP executable.
    // Then: its exact ACK and final-output assertions are the same as the other Rust engines'.
    assert_uneven_prefix(
        session_case(&root),
        &ordinary.directory.path("outputs/output.tensorpack"),
    )
}

#[rstest::rstest]
#[case::binary32(false, 7)]
#[case::bfloat16(true, 7)]
#[case::safety_maximum(true, 2_147_483_647)]
fn should_publish_actual_hip_prefix_below_k_when_forward_open_is_a_scalar_maximum(
    #[case] bfloat16: bool,
    #[case] maximum: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: the real HIP fixture's first input, not a fabricated expected prediction.
    let (session, mut ordinary) = session_fixture(bfloat16, maximum)?;
    ordinary.set_input("input", session.input("step_00000000_input")?.to_vec());
    let output = ordinary.run("forward")?;
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let root = session.directory.path("");
    // When: the native owner admits the maximum and runs just one forward, below K=3.
    // Then: FINISHED reports one and the actual output equals that ordinary first-input call.
    assert_completed_prefix(
        session_case(&root),
        &ordinary.directory.path("outputs/output.tensorpack"),
        maximum,
        1,
    )
}

#[rstest::rstest]
#[case::early_finish("early_finish", 2)]
#[case::trailing_after_finish("trailing_after_finish", 2)]
#[case::truncated_command("truncated_command", 4)]
#[case::excess_work("excess_work", 2)]
fn should_refuse_invalid_terminal_controls_when_hip_session_has_prepared_state(
    #[case] fault: &str,
    #[case] exit: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: the CubeCL HIP engine's own finite three-input request.
    let (session, _ordinary) = session_fixture(true, 3)?;
    let root = session.directory.path("");
    // When: the shared pipe control delivers the named invalid terminal command.
    // Then: only the engine's ordinary classified failure report may publish.
    assert_terminal_refusal(session_case(&root), fault, exit)
}

#[test]
fn should_preserve_committed_report_when_hip_session_loses_its_terminal_reader()
-> Result<(), Box<dyn Error>> {
    // Given: one real CubeCL HIP request whose complete RUN will synchronize native work.
    let (session, _ordinary) = session_fixture(true, 3)?;
    let root = session.directory.path("");
    // When: the shared control closes the response reader after consuming the RUN ACK.
    // Then: its committed-output/report assertions reject replacement by a transport error.
    assert_closed_response(session_case(&root))
}
