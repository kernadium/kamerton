//! Shared test-only framed session verifier for delayed-completion `RUN` ACK controls.

#[path = "delayed_completion_gate.rs"]
mod gate;
#[path = "delayed_completion_pipe.rs"]
mod pipe;

pub use gate::{
    CompletionGateController, CompletionGateGuard, CompletionGateHook, DetachedPrepared,
    completion_gate_pair, current_completion_gate, install_completion_gate,
};
pub use pipe::{PipeReader, PipeWriter, pipe_pair};

use super::{SessionEngine, serve_channels};
use crate::request_roles::train_sequence::{
    self,
    test_fixtures::{OPTIMIZER_STATE, PROTOCOL, TENSORPACK},
};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, ProtocolJsonValue, parse_json,
    snapshot_json::{field, object, string},
};
use kamerton_cryptography::sha256_hex;
use kamerton_runner_support::{
    RunnerInvocation,
    ordinary_session::{read_frame, write_frame},
};
use std::{
    error::Error,
    ffi::OsString,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

const DEFAULT_HOLD_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_FRAME_READ_TIMEOUT: Duration = Duration::from_secs(120);
const PENDING_ACK_WINDOW: Duration = Duration::from_millis(50);

/// Protocol maximum cyclic `train_sequence_control` step bound (`2^31 - 1`).
pub const CYCLIC_TRAIN_LIMIT: usize = 2_147_483_647;

/// Standard four output declarations for ordinary `train` sessions.
pub const CYCLIC_TRAIN_OUTPUTS: &[(&str, (&str, &str))] = &[
    ("next_parameters", TENSORPACK),
    ("next_optimizer_state", OPTIMIZER_STATE),
    ("next_optimizer_state_tensorpack", TENSORPACK),
    ("next_neuron_reset_ledger", OPTIMIZER_STATE),
];

/// Builds staged input file records for a two-pair cyclic `train` session control.
#[must_use]
pub fn cyclic_train_input_files(
    base_entries: Vec<(&'static str, (&'static str, &'static str), Vec<u8>)>,
    pair0: (Vec<u8>, Vec<u8>),
    pair1: (Vec<u8>, Vec<u8>),
) -> Vec<(String, (&'static str, &'static str), Vec<u8>)> {
    let mut input_files: Vec<(String, (&'static str, &'static str), Vec<u8>)> = base_entries
        .into_iter()
        .map(|(name, kind, bytes)| (name.to_owned(), kind, bytes))
        .collect();
    input_files.push((
        train_sequence::CONTROL_ROLE.to_owned(),
        PROTOCOL,
        br#"{"schema":"kamerton.train-sequence-control/v1","step_count":2147483647}"#.to_vec(),
    ));
    for (ordinal, (input, target)) in [(0, pair0), (1, pair1)] {
        input_files.push((format!("step_{ordinal:08}_input"), TENSORPACK, input));
        input_files.push((format!("step_{ordinal:08}_target"), TENSORPACK, target));
    }
    input_files
}

/// Builds a two-step cyclic `train` delayed-completion specification over `CYCLIC_TRAIN_OUTPUTS`.
#[must_use]
pub const fn cyclic_train_spec<'a>(
    request_id: &'a str,
    configuration: &'a AdmittedConfiguration,
    input_files: &'a [(String, (&'static str, &'static str), Vec<u8>)],
) -> DelayedSessionSpec<'a> {
    DelayedSessionSpec {
        verb: "train",
        request_id,
        configuration,
        input_files,
        expected_outputs: CYCLIC_TRAIN_OUTPUTS,
        work_limit: CYCLIC_TRAIN_LIMIT,
        run_count: 2,
        expected_holds: 2,
    }
}

/// Complete specification of one ordinary framed session delayed-completion control.
pub struct DelayedSessionSpec<'a> {
    /// Ordinary session verb (`"train"` or `"forward"`).
    pub verb: &'a str,
    /// Protocol request identifier.
    pub request_id: &'a str,
    /// Admitted engine configuration.
    pub configuration: &'a AdmittedConfiguration,
    /// Input `(role_name, (contract_id, media_type), bytes)` staged in the temp root.
    pub input_files: &'a [(String, (&'static str, &'static str), Vec<u8>)],
    /// Declared `(output_name, (contract_id, media_type))` artifacts under `outputs/`.
    pub expected_outputs: &'a [(&'static str, (&'static str, &'static str))],
    /// Declared `OPEN.session_work_limit`.
    pub work_limit: usize,
    /// `RUN.work_count` sent in the single tested `RUN` frame.
    pub run_count: usize,
    /// Exact number of completion-sync barriers expected during that `RUN` frame.
    pub expected_holds: usize,
}

/// Drives the shipped `ordinary_session::serve` loop with default timeouts and proves `RUN` ACK
/// stays pending until every awaited completion future is released, with zero premature outputs.
///
/// # Errors
/// Returns an error if framing, completion blocking, bounded frame reads, ACK verification, exit
/// code `Ok(0)`, or report/output verification fails.
pub fn verify_delayed_completion_session<Engine, Guard, Install>(
    spec: &DelayedSessionSpec<'_>,
    controller: CompletionGateController,
    install_gate: Install,
) -> Result<(), Box<dyn Error>>
where
    Engine: SessionEngine,
    Install: FnOnce() -> Guard + Send + 'static,
{
    verify_delayed_completion_session_with_timeouts::<Engine, Guard, Install>(
        spec,
        controller,
        install_gate,
        DEFAULT_HOLD_TIMEOUT,
        DEFAULT_FRAME_READ_TIMEOUT,
    )
}

/// Variant with explicit hold and frame-read deadlines for bounded negative controls.
///
/// # Errors
/// Returns an error within the supplied deadlines on early ACK, bypassed/detached waits, extra
/// unexpected holds, nonzero exit, or missing outputs.
pub fn verify_delayed_completion_session_with_timeouts<Engine, Guard, Install>(
    spec: &DelayedSessionSpec<'_>,
    mut controller: CompletionGateController,
    install_gate: Install,
    hold_timeout: Duration,
    frame_read_timeout: Duration,
) -> Result<(), Box<dyn Error>>
where
    Engine: SessionEngine,
    Install: FnOnce() -> Guard + Send + 'static,
{
    let root = create_temp_root(spec.request_id)?;
    let request = stage_request_json(&root, spec)?;
    let invocation = build_invocation(&root, spec.verb)?;
    let (to_session, mut session_in) = pipe_pair();
    let (mut session_out, mut from_session) = pipe_pair();
    let worker = thread::spawn(move || {
        let _guard = install_gate();
        serve_channels::<Engine>(&invocation, &mut session_in, &mut session_out)
    });

    let result = drive_frames(
        &root,
        spec,
        request,
        &mut controller,
        to_session,
        &mut from_session,
        FrameTimeouts {
            hold: hold_timeout,
            frame_read: frame_read_timeout,
        },
    );
    if result.is_err() {
        controller.abort_all();
    }
    let exit_code = worker
        .join()
        .map_err(|_| "session worker thread panicked".to_owned());
    let final_result = match (result, exit_code) {
        (Err(error), _) => Err(error),
        (Ok(()), Err(panic_error)) => Err(panic_error.into()),
        (Ok(()), Ok(Ok(0))) => {
            verify_committed_outputs(&root.join("outputs"), spec.expected_outputs)
        }
        (Ok(()), Ok(other)) => {
            Err(format!("session exited with {other:?} instead of Ok(0)").into())
        }
    };
    let _ = fs::remove_dir_all(&root);
    final_result
}

#[derive(Clone, Copy)]
struct FrameTimeouts {
    hold: Duration,
    frame_read: Duration,
}

fn drive_frames(
    root: &Path,
    spec: &DelayedSessionSpec<'_>,
    request: ProtocolJsonValue,
    controller: &mut CompletionGateController,
    mut to_session: PipeWriter,
    from_session: &mut PipeReader,
    timeouts: FrameTimeouts,
) -> Result<(), Box<dyn Error>> {
    send_frame(&mut to_session, &open_frame(request, spec.work_limit))?;
    assert_kind(
        &read_stage_frame(from_session, "READY", root, timeouts.frame_read)?,
        "ready",
    )?;

    send_frame(&mut to_session, &run_frame(1, spec.run_count))?;
    let outputs_dir = root.join("outputs");
    for hold in 0..spec.expected_holds {
        controller.wait_until_blocked_or_early_output(from_session, hold, timeouts.hold)?;
        if from_session.has_pending_bytes_within(PENDING_ACK_WINDOW) {
            return Err(format!("RUN ACK arrived early while hold {hold} was active").into());
        }
        if fs::read_dir(&outputs_dir)?.next().is_some() {
            return Err(format!("outputs published early while hold {hold} was active").into());
        }
        controller.release()?;
    }

    let ack = read_stage_frame(from_session, "RUN ACK", root, timeouts.frame_read)?;
    assert_kind(&ack, "completed")?;
    assert_number(&ack, "completed_work", spec.run_count)?;
    assert_number(&ack, "completed_total_work", spec.run_count)?;

    send_frame(&mut to_session, &finish_frame(2))?;
    drop(to_session);
    let finished = read_stage_frame(from_session, "FINISH ACK", root, timeouts.frame_read)?;
    assert_kind(&finished, "finished")?;
    assert_number(&finished, "completed_total_work", spec.run_count)?;
    Ok(())
}

fn verify_committed_outputs(
    outputs_dir: &Path,
    expected_outputs: &[(&str, (&str, &str))],
) -> Result<(), Box<dyn Error>> {
    let report = parse_json(&fs::read(outputs_dir.join("report.json"))?)?;
    if field(&report, "status") != Some(string("success"))
        || field(&report, "exit_code") != Some(ProtocolJsonValue::Number("0".into()))
    {
        return Err("committed report did not record status=success and exit_code=0".into());
    }
    for (name, _) in expected_outputs {
        let path = outputs_dir.join(format!("{name}.bin"));
        if !path.is_file() {
            return Err(format!("declared output missing after FINISH: {}", path.display()).into());
        }
    }
    Ok(())
}

fn stage_request_json(
    root: &Path,
    spec: &DelayedSessionSpec<'_>,
) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let mut inputs = Vec::with_capacity(spec.input_files.len());
    for (name, (contract, media), bytes) in spec.input_files {
        let file_name = format!("{name}.bin");
        fs::write(root.join(&file_name), bytes)?;
        inputs.push(object(vec![
            ("name", string(name)),
            ("contract_id", string(contract)),
            ("media_type", string(media)),
            ("path", string(&file_name)),
            ("byte_count", string(bytes.len().to_string())),
            ("sha256", string(sha256_hex(bytes))),
        ]));
    }
    let outputs = spec
        .expected_outputs
        .iter()
        .map(|(name, (contract, media))| {
            object(vec![
                ("name", string(name)),
                ("contract_id", string(contract)),
                ("media_type", string(media)),
                ("path", string(format!("outputs/{name}.bin"))),
            ])
        })
        .collect::<Vec<_>>();
    let exec = spec
        .configuration
        .execution_configuration()
        .to_protocol_execution();
    let requested_execution = object(vec![
        ("engine_id", string(exec.engine_id())),
        ("backend_id", string(exec.backend_id())),
        ("provider_id", string(exec.provider_id())),
        ("configuration_id", string(exec.configuration_id())),
        ("target_id", string(exec.target_id())),
        ("device_id", string(exec.device_id())),
        ("master_dtype", string(exec.master_dtype())),
        ("compute_dtype", string(exec.compute_dtype())),
        ("accumulation_dtype", string(exec.accumulation_dtype())),
        ("storage_dtype", string(exec.storage_dtype())),
        (
            "materialization_permission",
            string(exec.materialization_permission()),
        ),
    ]);
    Ok(object(vec![
        ("contract_id", string(ENGINE_PROTOCOL_CONTRACT_ID)),
        ("request_id", string(spec.request_id)),
        ("verb", string(spec.verb)),
        ("output_directory", string("outputs")),
        ("requested_execution", requested_execution),
        ("allow_substitution", ProtocolJsonValue::Boolean(false)),
        (
            "configuration",
            parse_json(&spec.configuration.serialize()?)?,
        ),
        (
            "inputs",
            ProtocolJsonValue::Array(inputs.into_boxed_slice()),
        ),
        (
            "expected_outputs",
            ProtocolJsonValue::Array(outputs.into_boxed_slice()),
        ),
    ]))
}

pub(super) fn build_invocation(
    root: &Path,
    verb: &str,
) -> Result<RunnerInvocation, Box<dyn Error>> {
    RunnerInvocation::parse(
        [
            OsString::from(verb),
            "--request".into(),
            root.join("request.json").into_os_string(),
            "--report".into(),
            root.join("outputs/report.json").into_os_string(),
        ],
        kamerton_runner_support::is_ordinary_verb,
    )
    .map_err(|_| "valid ordinary session invocation required".into())
}

fn create_temp_root(tag: &str) -> Result<PathBuf, Box<dyn Error>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "kamerton-delayed-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(root.join("outputs"))?;
    Ok(root)
}

pub(super) fn open_frame(request: ProtocolJsonValue, limit: usize) -> ProtocolJsonValue {
    object(vec![
        ("kind", string("open")),
        ("request", request),
        ("sequence", ProtocolJsonValue::Number("0".into())),
        ("session_id", string("0123456789abcdef0123456789abcdef")),
        (
            "session_work_limit",
            ProtocolJsonValue::Number(limit.to_string().into()),
        ),
    ])
}

pub(super) fn run_frame(sequence: u64, count: usize) -> ProtocolJsonValue {
    object(vec![
        ("kind", string("run")),
        (
            "sequence",
            ProtocolJsonValue::Number(sequence.to_string().into()),
        ),
        (
            "work_count",
            ProtocolJsonValue::Number(count.to_string().into()),
        ),
    ])
}

pub(super) fn finish_frame(sequence: u64) -> ProtocolJsonValue {
    object(vec![
        ("kind", string("finish")),
        (
            "sequence",
            ProtocolJsonValue::Number(sequence.to_string().into()),
        ),
    ])
}

fn send_frame(writer: &mut impl Write, frame: &ProtocolJsonValue) -> Result<(), Box<dyn Error>> {
    write_frame(writer, frame).map_err(|error| format!("write frame failed: {error:?}").into())
}

fn read_stage_frame(
    reader: &mut PipeReader,
    stage: &str,
    root: &Path,
    timeout: Duration,
) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    reader.set_read_deadline(Some(Instant::now() + timeout));
    let outcome = read_frame(reader);
    let timed_out = reader.take_timed_out();
    reader.set_read_deadline(None);
    match outcome {
        Ok(bytes) => Ok(parse_json(&bytes)?),
        Err(error) => {
            if timed_out {
                return Err(format!(
                    "read {stage} frame timed out after {timeout:?} (unexpected extra pending hold)"
                )
                .into());
            }
            let report = fs::read_to_string(root.join("outputs/report.json")).unwrap_or_default();
            Err(format!("read {stage} frame failed: {error:?} (report={report})").into())
        }
    }
}

fn assert_kind(frame: &ProtocolJsonValue, expected: &str) -> Result<(), Box<dyn Error>> {
    if field(frame, "kind") != Some(string(expected)) {
        return Err(format!("expected frame kind={expected:?}, got {frame:?}").into());
    }
    Ok(())
}

fn assert_number(
    frame: &ProtocolJsonValue,
    member: &str,
    expected: usize,
) -> Result<(), Box<dyn Error>> {
    let want = ProtocolJsonValue::Number(expected.to_string().into());
    if field(frame, member) != Some(want) {
        return Err(format!("expected {member}={expected}, got {frame:?}").into());
    }
    Ok(())
}
