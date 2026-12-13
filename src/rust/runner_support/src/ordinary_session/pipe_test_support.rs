//! Shared real-pipe behavioral controls; each engine supplies its own fixtures and source carrier.

use super::{read_frame, write_frame};
use crate::SourceContext;
use kamerton_contracts::v1::{
    ProtocolJsonValue, canonicalize_protocol_json, parse_json,
    snapshot_json::{field, object, string},
};
use kamerton_cryptography::sha256_hex;
use std::{
    error::Error,
    fs,
    io::Write,
    path::Path,
    process::{Child, Command, Stdio},
};

type Result<Value = ()> = std::result::Result<Value, Box<dyn Error>>;

/// Declares the four real-pipe terminal refusals without duplicating their rstest matrix.
/// The caller retains its complete descriptive function, fixture and behavioral assertions.
#[macro_export]
macro_rules! terminal_refusal_cases {
    ($test:item) => {
        #[rstest::rstest]
        #[case::early_finish("early_finish", 2)]
        #[case::trailing_after_finish("trailing_after_finish", 2)]
        #[case::truncated_command("truncated_command", 4)]
        #[case::excess_work("excess_work", 2)]
        $test
    };
}

/// An engine-owned authored request fixture and the actual binary/source to test.
#[derive(Clone, Copy)]
pub struct SessionCase<'case> {
    /// Ordinary operation explicitly chosen by this engine-owned fixture.
    pub verb: &'case str,
    /// Shipped executable supplied by the consuming engine's Cargo integration test.
    pub binary: &'case Path,
    /// Request directory with its own authenticated inputs and output directory.
    pub root: &'case Path,
    /// Actual compiled source carrier supplied by that engine's registered builder.
    pub source: &'case [u8],
    /// Request-relative final numerical output monitored by the control.
    pub output: &'case Path,
    /// Request-relative ordinary report destination, chosen by the engine fixture.
    pub report: &'case Path,
}

const NONCE: &str = "0123456789abcdef0123456789abcdef";

struct SessionChild(Option<Child>);
impl Drop for SessionChild {
    fn drop(&mut self) {
        if let Some(child) = &mut self.0 {
            let _kill = child.kill();
            let _wait = child.wait();
        }
    }
}
impl SessionChild {
    fn start(case: SessionCase<'_>) -> Result<Self> {
        let root = case.root;
        // The registered builder supplies this exact carrier to both binary and test crate.
        // Unbound direct-Cargo builds cannot mint it or silently skip this native control.
        SourceContext::from_embedded(case.source).ok_or("registered compiled source required")?;
        fs::write(root.join("source-binding.json"), case.source)?;
        let reference = canonicalize_protocol_json(&object(vec![
            ("path", string("source-binding.json")),
            (
                "byte_count",
                ProtocolJsonValue::Number(case.source.len().to_string().into()),
            ),
            ("sha256", string(sha256_hex(case.source))),
        ]))?;
        Ok(Self(Some(
            Command::new(case.binary)
                .args([case.verb, "--session", "--report"])
                .arg(case.report)
                .current_dir(root)
                .env(
                    "KAMERTON_SOURCE_BINDING_REFERENCE",
                    String::from_utf8(reference)?,
                )
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?,
        )))
    }
    fn send(&mut self, body: &ProtocolJsonValue) -> Result<()> {
        let child = self.0.as_mut().ok_or("child absent")?;
        write_frame(child.stdin.as_mut().ok_or("stdin absent")?, body)
            .map_err(|error| format!("write: {error:?}"))?;
        Ok(())
    }
    fn send_together(
        &mut self,
        first: &ProtocolJsonValue,
        second: &ProtocolJsonValue,
    ) -> Result<()> {
        let mut frames = Vec::new();
        write_frame(&mut frames, first).map_err(|error| format!("first frame: {error:?}"))?;
        write_frame(&mut frames, second).map_err(|error| format!("second frame: {error:?}"))?;
        self.0
            .as_mut()
            .ok_or("child absent")?
            .stdin
            .as_mut()
            .ok_or("stdin absent")?
            .write_all(&frames)?;
        Ok(())
    }
    fn receive(&mut self) -> Result<ProtocolJsonValue> {
        let child = self.0.as_mut().ok_or("child absent")?;
        let bytes = read_frame(child.stdout.as_mut().ok_or("stdout absent")?)
            .map_err(|error| format!("read: {error:?}"))?;
        Ok(parse_json(&bytes)?)
    }
    fn close_input(&mut self) -> Result<()> {
        self.0.as_mut().ok_or("child absent")?.stdin.take();
        Ok(())
    }
    fn finish(mut self, expected: i32) -> Result<()> {
        let output = self.0.take().ok_or("child absent")?.wait_with_output()?;
        assert_eq!(output.status.code(), Some(expected), "{output:?}");
        assert!(
            output.stdout.is_empty(),
            "unframed stdout after last response: {output:?}"
        );
        Ok(())
    }
}

fn command(kind: &str, sequence: u64, count: Option<usize>) -> ProtocolJsonValue {
    let mut fields = vec![
        ("kind", string(kind)),
        (
            "sequence",
            ProtocolJsonValue::Number(sequence.to_string().into()),
        ),
    ];
    if let Some(count) = count {
        fields.push((
            "work_count",
            ProtocolJsonValue::Number(count.to_string().into()),
        ));
    }
    object(fields)
}

fn send_open(case: SessionCase<'_>, child: &mut SessionChild, total: usize) -> Result<Vec<u8>> {
    let root = case.root;
    let raw = fs::read(root.join("request.json"))?;
    // Prove the engine does not reread/synthesize the anchor's request file.
    fs::rename(
        root.join("request.json"),
        root.join("retained-opening.json"),
    )?;
    child.send(&object(vec![
        ("kind", string("open")),
        ("request", parse_json(&raw)?),
        ("sequence", ProtocolJsonValue::Number("0".into())),
        ("session_id", string(NONCE)),
        (
            "session_work_limit",
            ProtocolJsonValue::Number(total.to_string().into()),
        ),
    ]))?;
    Ok(raw)
}

fn open(case: SessionCase<'_>, child: &mut SessionChild, total: usize) -> Result<Vec<u8>> {
    let raw = send_open(case, child, total)?;
    let ready = child.receive()?;
    assert_eq!(field(&ready, "kind"), Some(string("ready")));
    assert_eq!(
        field(&ready, "initial_request_sha256"),
        Some(string(sha256_hex(&raw)))
    );
    assert_eq!(
        field(&ready, "source_binding"),
        Some(parse_json(case.source)?)
    );
    assert_eq!(
        field(&ready, "session_work_limit"),
        Some(ProtocolJsonValue::Number(total.to_string().into()))
    );
    assert!(!case.root.join(case.report).exists());
    Ok(raw)
}

/// Checks uneven RUN prefixes, exact cumulative acknowledgements and ordinary final-output parity.
///
/// # Errors
/// Returns a real fixture, process or protocol failure; assertions reject incorrect results.
pub fn assert_uneven_prefix(case: SessionCase<'_>, expected_output: &Path) -> Result {
    let root = case.root;
    let mut child = SessionChild::start(case)?;
    open(case, &mut child, 7)?;
    child.send(&command("empty", 1, None))?;
    assert_eq!(field(&child.receive()?, "kind"), Some(string("empty")));
    // When: every RUN except the last is shorter than K; no call resets ordinal zero.
    let mut completed = 0;
    for (index, count) in [1, 2, 1, 3].into_iter().enumerate() {
        child.send(&command("run", index as u64 + 2, Some(count)))?;
        let ack = child.receive()?;
        completed += count;
        assert_eq!(
            field(&ack, "completed_work"),
            Some(ProtocolJsonValue::Number(count.to_string().into()))
        );
        assert_eq!(
            field(&ack, "completed_total_work"),
            Some(ProtocolJsonValue::Number(completed.to_string().into()))
        );
        assert!(!root.join(case.report).exists());
    }
    require_finished_prefix(case, child, expected_output, 6, 7)
}

/// Checks a witnessed prefix may FINISH below K and below a scalar declared maximum.
/// # Errors
/// Returns actual process/protocol errors; the caller owns the independent ordinary prediction.
pub fn assert_completed_prefix(
    case: SessionCase<'_>,
    expected_output: &Path,
    maximum: usize,
    count: usize,
) -> Result {
    assert_completed_runs(case, expected_output, maximum, &[count])
}

/// Checks one or more positive RUN chunks and early FINISH below a scalar declared maximum.
/// # Errors
/// Returns actual process/protocol errors; the caller supplies the expected final output artifact.
pub fn assert_completed_runs(
    case: SessionCase<'_>,
    expected_output: &Path,
    maximum: usize,
    runs: &[usize],
) -> Result {
    let mut child = SessionChild::start(case)?;
    open(case, &mut child, maximum)?;
    let mut completed = 0;
    for (index, &count) in runs.iter().enumerate() {
        child.send(&command("run", index as u64 + 1, Some(count)))?;
        let ack = child.receive()?;
        completed += count;
        assert_eq!(field(&ack, "kind"), Some(string("completed")));
        assert_eq!(
            field(&ack, "completed_work"),
            Some(ProtocolJsonValue::Number(count.to_string().into()))
        );
        assert_eq!(
            field(&ack, "completed_total_work"),
            Some(ProtocolJsonValue::Number(completed.to_string().into()))
        );
        assert!(!case.root.join(case.output).exists());
        assert!(!case.root.join(case.report).exists());
    }
    require_finished_prefix(
        case,
        child,
        expected_output,
        runs.len() as u64 + 1,
        completed,
    )
}

/// Checks an exact-mode session refuses FINISH after a strictly partial RUN prefix.
/// # Errors
/// Returns fixture/process failures; assertions verify exit 2 and absent numerical output.
pub fn assert_partial_finish_refusal(case: SessionCase<'_>, total: usize, prefix: usize) -> Result {
    let mut child = SessionChild::start(case)?;
    open(case, &mut child, total)?;
    child.send(&command("run", 1, Some(prefix)))?;
    let ack = child.receive()?;
    assert_eq!(
        field(&ack, "completed_total_work"),
        Some(ProtocolJsonValue::Number(prefix.to_string().into()))
    );
    child.send(&command("finish", 2, None))?;
    require_terminal_failure(case, child, 2)
}

fn require_finished_prefix(
    case: SessionCase<'_>,
    mut child: SessionChild,
    expected_output: &Path,
    sequence: u64,
    completed: usize,
) -> Result {
    let root = case.root;
    child.send(&command("finish", sequence, None))?;
    child.close_input()?;
    let finished = child.receive()?;
    child.finish(0)?;
    // Then: the actual committed final tensor agrees with ordinary execution, report bytes bind.
    assert_eq!(
        fs::read(root.join(case.output))?,
        fs::read(expected_output)?
    );
    let report = field(&finished, "report").ok_or("report reference absent")?;
    assert_eq!(
        field(&report, "sha256"),
        Some(string(sha256_hex(&fs::read(root.join(case.report))?)))
    );
    assert_eq!(
        field(&finished, "completed_total_work"),
        Some(ProtocolJsonValue::Number(completed.to_string().into()))
    );
    Ok(())
}

/// Checks a malformed terminal control publishes only the ordinary failure report.
///
/// # Errors
/// Returns fixture/process failures; the caller supplies the named fault and expected exit.
pub fn assert_terminal_refusal(case: SessionCase<'_>, fault: &str, exit: i32) -> Result {
    let mut child = SessionChild::start(case)?;
    open(case, &mut child, 3)?;
    // When: one actual protocol violation is delivered through the real child pipe.
    match fault {
        "early_finish" => child.send(&command("finish", 1, None))?,
        "excess_work" => {
            child.send(&command("run", 1, Some(1)))?;
            let ack = child.receive()?;
            assert_eq!(
                field(&ack, "completed_total_work"),
                Some(ProtocolJsonValue::Number("1".into()))
            );
            assert!(!case.root.join(case.output).exists());
            assert!(!case.root.join(case.report).exists());
            child.send_together(&command("run", 2, Some(3)), &command("finish", 3, None))?;
        }
        "truncated_command" => {
            child
                .0
                .as_mut()
                .ok_or("child absent")?
                .stdin
                .as_mut()
                .ok_or("stdin absent")?
                .write_all(&[0, 0, 0, 20, b'{'])?;
        }
        "trailing_after_finish" => {
            child.send(&command("run", 1, Some(3)))?;
            child.receive()?;
            child.send_together(&command("finish", 2, None), &command("empty", 3, None))?;
        }
        _ => return Err("unknown control mutation".into()),
    }
    // Then: no numerical output or guessed-success report is published; the ordinary error is retained.
    require_terminal_failure(case, child, exit)
}

/// Checks a broken terminal response cannot replace an already committed success report.
///
/// # Errors
/// Returns fixture/process failures; assertions inspect the actual retained report and output.
pub fn assert_closed_response(case: SessionCase<'_>) -> Result {
    let root = case.root;
    let mut child = SessionChild::start(case)?;
    let request = open(case, &mut child, 3)?;
    child.send(&command("run", 1, Some(3)))?;
    child.receive()?;
    // When: only the response reader closes before FINISH/half-close permits publication.
    child.0.as_mut().ok_or("child absent")?.stdout.take();
    child.send(&command("finish", 2, None))?;
    child.close_input()?;
    child.finish(4)?;
    // Then: transport exit4 cannot overwrite or relabel the already committed ordinary result.
    let report = parse_json(&fs::read(root.join(case.report))?)?;
    assert_eq!(field(&report, "status"), Some(string("success")));
    assert_eq!(
        field(&report, "request_sha256"),
        Some(string(sha256_hex(&request)))
    );
    assert!(root.join(case.output).is_file());
    Ok(())
}

/// Checks an actual numerical refusal after an acknowledged prefix terminates its owner.
///
/// # Errors
/// Returns real process/fixture failures; the engine supplies the later failing numerical batch.
pub fn assert_failed_prefix(case: SessionCase<'_>, exit: i32) -> Result {
    let mut child = SessionChild::start(case)?;
    open(case, &mut child, 3)?;
    child.send(&command("run", 1, Some(1)))?;
    let ack = child.receive()?;
    assert_eq!(field(&ack, "kind"), Some(string("completed")));
    assert_eq!(
        field(&ack, "completed_work"),
        Some(ProtocolJsonValue::Number("1".into()))
    );
    assert_eq!(
        field(&ack, "completed_total_work"),
        Some(ProtocolJsonValue::Number("1".into()))
    );
    assert!(!case.root.join(case.report).exists());
    assert!(!case.root.join(case.output).exists());
    child.send(&command("run", 2, Some(2)))?;
    require_terminal_failure(case, child, exit)
}

/// Checks an opening or broken prepublication reader yields only the ordinary failure report.
///
/// # Errors
/// Returns real process/fixture failures; the phase names select actual pipe boundary controls.
pub fn assert_prepublication_refusal(case: SessionCase<'_>, phase: &str, exit: i32) -> Result {
    let mut child = SessionChild::start(case)?;
    match phase {
        "opening" => {
            send_open(case, &mut child, 3)?;
        }
        "ready_reader" => {
            child.0.as_mut().ok_or("child absent")?.stdout.take();
            send_open(case, &mut child, 3)?;
        }
        "run_reader" => {
            open(case, &mut child, 3)?;
            child.0.as_mut().ok_or("child absent")?.stdout.take();
            child.send(&command("run", 1, Some(1)))?;
        }
        _ => return Err("unknown prepublication boundary".into()),
    }
    require_terminal_failure(case, child, exit)
}

fn require_terminal_failure(case: SessionCase<'_>, mut child: SessionChild, exit: i32) -> Result {
    child.close_input()?;
    child.finish(exit)?;
    assert!(!case.root.join(case.output).exists());
    let report = parse_json(&fs::read(case.root.join(case.report))?)?;
    assert_eq!(
        field(&report, "exit_code"),
        Some(ProtocolJsonValue::Number(exit.to_string().into()))
    );
    assert_ne!(field(&report, "status"), Some(string("success")));
    Ok(())
}
