//! Burn-owned CPU/ROCm fixtures consume the same real-pipe controls as the Rust family.

use super::{
    CPU_EXECUTION, ProcessDirectory,
    when_resident_forward_is_published::{Fixture, GraphCall, input},
};
use kamerton_runner_support::ordinary_session::pipe_test_support::{
    SessionCase, assert_closed_response, assert_completed_prefix, assert_terminal_refusal,
    assert_uneven_prefix,
};
use std::{error::Error, fs, path::Path};

const COMPILED_SOURCE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/source-binding.json"));

#[path = "when_ordinary_sessions_are_published/cyclic_training.rs"]
mod cyclic_training;
#[path = "when_ordinary_sessions_are_published/training.rs"]
mod training;

fn session_case(directory: &ProcessDirectory) -> SessionCase<'_> {
    SessionCase {
        verb: "forward",
        binary: Path::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_burn")),
        root: &directory.root,
        source: COMPILED_SOURCE,
        output: Path::new("out/output.tpk"),
        report: Path::new("out/report.json"),
    }
}

fn session_fixture(
    execution: &str,
    dtype: &str,
    count: usize,
) -> Result<(Fixture, ProcessDirectory), Box<dyn Error>> {
    let fixture = Fixture::initialize_route(dtype, execution)?;
    let directory = ProcessDirectory::new()?;
    let first = input([0.25, -0.5])?;
    let second = input([-0.5, 0.75])?;
    let third = input([1.25, -0.25])?;
    let control =
        format!(r#"{{"forward_count":{count},"schema":"kamerton.forward-sequence-control/v1"}}"#)
            .into_bytes();
    let bytes = fixture.prepare_graph_request(
        &directory,
        &[
            ("parameters", &fixture.parameters),
            ("forward_sequence_control", &control),
            ("step_00000000_input", &first),
            ("step_00000001_input", &second),
            ("step_00000002_input", &third),
        ],
        &GraphCall {
            verb: "forward",
            expected: 0,
            materialize_numerical_inputs: true,
        },
    )?;
    fs::write(directory.root.join("request.json"), bytes)?;
    Ok((fixture, directory))
}

fn forward_pair(
    execution: &str,
    dtype: &str,
    maximum: usize,
) -> Result<(Fixture, ProcessDirectory, ProcessDirectory), Box<dyn Error>> {
    let (fixture, session) = session_fixture(execution, dtype, maximum)?;
    let ordinary = ProcessDirectory::new()?;
    let final_input = input([0.25, -0.5])?;
    fixture.forward(
        &ordinary,
        &[("parameters", &fixture.parameters), ("input", &final_input)],
        0,
    )?;
    Ok((fixture, session, ordinary))
}

fn uneven_prefix(execution: &str, dtype: &str) -> Result<(), Box<dyn Error>> {
    let (_fixture, session, ordinary) = forward_pair(execution, dtype, 7)?;
    assert_uneven_prefix(
        session_case(&session),
        &ordinary.root.join("out/output.tpk"),
    )
}

fn completed_prefix(execution: &str, dtype: &str, maximum: usize) -> Result<(), Box<dyn Error>> {
    let (_fixture, session, ordinary) = forward_pair(execution, dtype, maximum)?;
    assert_completed_prefix(
        session_case(&session),
        &ordinary.root.join("out/output.tpk"),
        maximum,
        1,
    )
}

#[rstest::rstest]
#[case::binary32("fp32", 7)]
#[case::bfloat16("bf16", 7)]
#[case::safety_maximum("bf16", 2_147_483_647)]
fn should_publish_actual_cpu_prefix_below_k_when_forward_open_is_only_a_maximum(
    #[case] dtype: &str,
    #[case] maximum: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: the eager CPU route and an ordinary same-route first-input prediction.
    // When: the real process admits K=3/maximum and FINISH follows just one completed forward.
    // Then: only actual work is reported and the maximum never sizes execution or allocation.
    completed_prefix(CPU_EXECUTION, dtype, maximum)
}

#[cfg(feature = "rocm")]
#[rstest::rstest]
#[case::partial_maximum(7)]
#[case::safety_maximum(2_147_483_647)]
fn should_publish_actual_rocm_prefix_below_k_when_forward_open_is_only_a_maximum(
    #[case] maximum: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: actual ROCm-owned resident tensors, never a CPU substitution.
    // When: the same production pipe completes one forward then FINISH below K and the maximum.
    // Then: the ordinary ROCm first-input result and actual completion witness agree.
    completed_prefix(super::EXECUTION, "bf16", maximum)
}

#[rstest::rstest]
#[case::binary32("fp32")]
#[case::bfloat16("bf16")]
fn should_preserve_absolute_input_cursor_when_burn_cpu_session_runs_uneven_prefixes(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: Burn's CPU state and three distinct authored inputs with seven admitted forwards.
    // When: the shared pipe control sends short uneven RUNs to the real executable.
    // Then: exact ACKs and the final prediction must agree with its ordinary CPU call.
    uneven_prefix(CPU_EXECUTION, dtype)
}

#[cfg(feature = "rocm")]
#[test]
fn should_preserve_absolute_input_cursor_when_burn_rocm_session_runs_uneven_prefixes()
-> Result<(), Box<dyn Error>> {
    // Given: the actual ROCm route, not a CPU substitution, owns the loaded model.
    // When: the same shared real-pipe control runs every admitted prefix on that route.
    // Then: synchronized ACKs and output must agree with its ordinary ROCm final-input call.
    uneven_prefix(super::EXECUTION, "bf16")
}

#[rstest::rstest]
#[case::early_finish("early_finish", 2)]
#[case::trailing_after_finish("trailing_after_finish", 2)]
#[case::truncated_command("truncated_command", 4)]
#[case::excess_work("excess_work", 2)]
fn should_refuse_invalid_terminal_controls_when_burn_session_has_prepared_state(
    #[case] fault: &str,
    #[case] exit: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: Burn's own finite three-input request and registered compiled source.
    let (_fixture, session) = session_fixture(CPU_EXECUTION, "bf16", 3)?;
    // When: the shared pipe control delivers the named invalid terminal command.
    // Then: no output may publish, and the ordinary failure report must retain the exact exit.
    assert_terminal_refusal(session_case(&session), fault, exit)
}

#[test]
fn should_preserve_committed_report_when_burn_cpu_session_loses_its_terminal_reader()
-> Result<(), Box<dyn Error>> {
    // Given: a real Burn CPU request whose admitted work will complete before publication.
    let (_fixture, session) = session_fixture(CPU_EXECUTION, "bf16", 3)?;
    // When: the shared control closes the terminal reader after the final RUN acknowledgement.
    // Then: the committed report/output must survive the transport error unchanged.
    assert_closed_response(session_case(&session))
}

#[cfg(feature = "rocm")]
#[test]
fn should_preserve_committed_report_when_burn_rocm_session_loses_its_terminal_reader()
-> Result<(), Box<dyn Error>> {
    // Given: a real Burn ROCm request retains its loaded GPU owner across RUN frames.
    let (_fixture, session) = session_fixture(super::EXECUTION, "bf16", 3)?;
    // When: the shared control closes the reader after consuming the synchronized final ACK.
    // Then: the same post-commit control must leave the successful output and report intact.
    assert_closed_response(session_case(&session))
}
