//! Mode routing for exact non-cyclic train versus positive-prefix cyclic train sessions.

use super::{
    PreparedSession, SessionEngine,
    delayed_completion::{
        build_invocation, finish_frame, open_frame as build_open_frame, run_frame,
    },
    opening_parse_mode, serve, session_work_mode,
};
use crate::operation_error::OperationFailure;

const PROTOCOL_CONTROL_ROLE: &str = "train_sequence_control";
const PROTOCOL_MAXIMUM_STEPS: usize = 2_147_483_647;
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues,
    OutputDeclaration, ProtocolJsonValue, educational_fp32_execution, parse_json,
    snapshot_json::{field, object, string},
};
use kamerton_runner_support::{
    OrdinaryRequest, RunnerInvocation,
    ordinary_session::{Open, SessionError, SessionWorkMode, read_frame, write_frame},
};
use std::{
    error::Error,
    fs,
    io::Cursor,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

struct StubPrepared {
    completed: usize,
    limit: usize,
}

impl PreparedSession for StubPrepared {
    type Product = usize;
    type Failure = OperationFailure;

    fn run(&mut self, count: usize) -> Result<u64, OperationFailure> {
        self.completed += count;
        Ok(self.completed as u64)
    }

    fn finish(self) -> Result<usize, OperationFailure> {
        if self.completed == 0 || self.completed > self.limit {
            return Err(OperationFailure::usage("invalid finish count"));
        }
        Ok(self.completed)
    }
}

struct StubEngine;

impl SessionEngine for StubEngine {
    type Failure = OperationFailure;
    type Prepared = StubPrepared;

    fn control_failure(error: SessionError) -> OperationFailure {
        error.into()
    }

    fn accepts_verb(verb: &str) -> bool {
        matches!(verb, "forward" | "train")
    }

    fn handles(request: &EngineRequest) -> bool {
        matches!(request.verb(), "forward" | "train")
    }

    fn prepare(
        _invocation: &RunnerInvocation,
        _request: &EngineRequest,
        open: &Open,
    ) -> Result<(StubPrepared, ProtocolJsonValue), OperationFailure> {
        Ok((
            StubPrepared {
                completed: 0,
                limit: open.work_limit,
            },
            ProtocolJsonValue::Null,
        ))
    }

    fn publish_success(ordinary: OrdinaryRequest<'_>, _product: usize) -> Result<u8, u8> {
        fs::write(
            ordinary.invocation.report_path(),
            br#"{"status":"success"}"#,
        )
        .map_err(|_| 4_u8)?;
        Ok(0)
    }

    fn publish_failure(
        _ordinary: OrdinaryRequest<'_>,
        failure: OperationFailure,
    ) -> Result<u8, u8> {
        Err(match failure.class {
            crate::operation_error::OperationFailureClass::Usage => 2,
            crate::operation_error::OperationFailureClass::NonFinite => 3,
            crate::operation_error::OperationFailureClass::Io => 4,
            crate::operation_error::OperationFailureClass::Failed
            | crate::operation_error::OperationFailureClass::Unimplemented => 1,
        })
    }
}

fn stub_invocation(root: &Path, verb: &str) -> Result<RunnerInvocation, Box<dyn Error>> {
    build_invocation(root, verb)
}

fn stub_request(verb: &str, include_control: bool) -> EngineRequest {
    let mut inputs = vec![ArtifactReference::new(
        "parameters".into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        "parameters.bin".into(),
        "64".into(),
        "a".repeat(64).into(),
    )];
    if include_control {
        inputs.push(ArtifactReference::new(
            PROTOCOL_CONTROL_ROLE.into(),
            ENGINE_PROTOCOL_CONTRACT_ID.into(),
            "application/json".into(),
            PROTOCOL_CONTROL_ROLE.into(),
            "64".into(),
            "b".repeat(64).into(),
        ));
    }
    EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "session-routing".into(),
        verb: verb.into(),
        output_directory: "outputs".into(),
        requested_execution: educational_fp32_execution(),
        allow_substitution: false,
        configuration: ProtocolJsonValue::Object(Box::new([])),
        inputs: inputs.into_boxed_slice(),
        expected_outputs: vec![OutputDeclaration::new(
            "next_parameters".into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            "outputs/next_parameters.bin".into(),
        )]
        .into_boxed_slice(),
    })
}

fn request_json(include_control: bool) -> ProtocolJsonValue {
    let mut inputs = vec![object(vec![
        ("name", string("parameters")),
        ("contract_id", string(kamerton_tensorpack::CONTRACT_ID)),
        ("media_type", string(kamerton_tensorpack::MEDIA_TYPE)),
        ("path", string("parameters.bin")),
        ("byte_count", string("64")),
        ("sha256", string("a".repeat(64))),
    ])];
    if include_control {
        inputs.push(object(vec![
            ("name", string(PROTOCOL_CONTROL_ROLE)),
            ("contract_id", string(ENGINE_PROTOCOL_CONTRACT_ID)),
            ("media_type", string("application/json")),
            ("path", string(PROTOCOL_CONTROL_ROLE)),
            ("byte_count", string("64")),
            ("sha256", string("b".repeat(64))),
        ]));
    }
    object(vec![
        ("contract_id", string(ENGINE_PROTOCOL_CONTRACT_ID)),
        ("request_id", string("session-routing")),
        ("verb", string("train")),
        ("output_directory", string("outputs")),
        (
            "requested_execution",
            object(vec![
                ("engine_id", string("rust_educational")),
                ("backend_id", string("cpu_scalar")),
                ("provider_id", string("project_owned_scalar")),
                (
                    "configuration_id",
                    string("rust_educational_cpu_scalar_fp32"),
                ),
                ("target_id", string("cpu")),
                ("device_id", string("host_cpu")),
                ("master_dtype", string("fp32")),
                ("compute_dtype", string("fp32")),
                ("accumulation_dtype", string("fp32")),
                ("storage_dtype", string("fp32")),
                ("materialization_permission", string("forbid")),
            ]),
        ),
        ("allow_substitution", ProtocolJsonValue::Boolean(false)),
        ("configuration", object(vec![])),
        (
            "inputs",
            ProtocolJsonValue::Array(inputs.into_boxed_slice()),
        ),
        (
            "expected_outputs",
            ProtocolJsonValue::Array(
                vec![object(vec![
                    ("name", string("next_parameters")),
                    ("contract_id", string(kamerton_tensorpack::CONTRACT_ID)),
                    ("media_type", string(kamerton_tensorpack::MEDIA_TYPE)),
                    ("path", string("outputs/next_parameters.bin")),
                ])]
                .into_boxed_slice(),
            ),
        ),
    ])
}

fn open_frame(include_control: bool, limit: usize) -> ProtocolJsonValue {
    build_open_frame(request_json(include_control), limit)
}

fn temp_root() -> Result<std::path::PathBuf, Box<dyn Error>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "kamerton-host-session-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(root.join("outputs"))?;
    Ok(root)
}

#[test]
fn should_select_work_mode_from_verb_and_train_control_presence() -> Result<(), Box<dyn Error>> {
    // Given: invocations for forward, train, and non-session verb with and without train control.
    let root = Path::new("session-fixture");
    let forward = stub_invocation(root, "forward")?;
    let train = stub_invocation(root, "train")?;
    let init = stub_invocation(root, "init")?;
    // When: opening and session work modes are selected.
    let forward_open = opening_parse_mode(&forward);
    let train_open = opening_parse_mode(&train);
    let init_open = opening_parse_mode(&init);
    // Then: only forward and cyclic train widen; plain train and others remain exact.
    assert_eq!(forward_open, SessionWorkMode::PositivePrefix);
    assert_eq!(train_open, SessionWorkMode::PositivePrefix);
    assert_eq!(init_open, SessionWorkMode::Exact);
    assert_eq!(
        session_work_mode(&forward, &stub_request("forward", false)),
        SessionWorkMode::PositivePrefix
    );
    assert_eq!(
        session_work_mode(&train, &stub_request("train", false)),
        SessionWorkMode::Exact
    );
    assert_eq!(
        session_work_mode(&train, &stub_request("train", true)),
        SessionWorkMode::PositivePrefix
    );
    Ok(())
}

#[test]
fn should_allow_positive_prefix_finish_for_cyclic_train_up_to_safety_maximum()
-> Result<(), Box<dyn Error>> {
    // Given: a cyclic train session declaring the 2^31-1 upper bound and finishing after 5 steps.
    let root = temp_root()?;
    let invocation = stub_invocation(&root, "train")?;
    let mut input_bytes = Vec::new();
    for frame in [
        open_frame(true, PROTOCOL_MAXIMUM_STEPS),
        run_frame(1, 2),
        run_frame(2, 3),
        finish_frame(3),
    ] {
        write_frame(&mut input_bytes, &frame).map_err(|e| format!("{e:?}"))?;
    }
    let mut output_bytes = Vec::new();
    // When: the shared session driver executes the cyclic train framing loop.
    let code = serve::<StubEngine>(
        &invocation,
        &mut Cursor::new(input_bytes),
        &mut output_bytes,
    )
    .map_err(|code| format!("unexpected exit {code}"))?;
    assert_eq!(code, 0);
    // Then: READY, two completed ACKs, and FINISHED report exact completed_total_work=5.
    let mut reader = Cursor::new(output_bytes);
    let ready = parse_json(&read_frame(&mut reader).map_err(|e| format!("{e:?}"))?)?;
    assert_eq!(field(&ready, "kind"), Some(string("ready")));
    for (work, total) in [("2", "2"), ("3", "5")] {
        let ack = parse_json(&read_frame(&mut reader).map_err(|e| format!("{e:?}"))?)?;
        assert_eq!(field(&ack, "kind"), Some(string("completed")));
        assert_eq!(
            field(&ack, "completed_work"),
            Some(ProtocolJsonValue::Number(work.into()))
        );
        assert_eq!(
            field(&ack, "completed_total_work"),
            Some(ProtocolJsonValue::Number(total.into()))
        );
    }
    let finished = parse_json(&read_frame(&mut reader).map_err(|e| format!("{e:?}"))?)?;
    assert_eq!(field(&finished, "kind"), Some(string("finished")));
    assert_eq!(
        field(&finished, "completed_total_work"),
        Some(ProtocolJsonValue::Number("5".into()))
    );
    fs::remove_dir_all(&root)?;
    Ok(())
}

#[test]
fn should_keep_exact_bounds_and_finish_for_non_cyclic_train_sessions() -> Result<(), Box<dyn Error>>
{
    // Given: non-cyclic train sessions attempting either work_limit=4097 or early FINISH at 1/3.
    let root = temp_root()?;
    let invocation = stub_invocation(&root, "train")?;
    let mut excess_open = Vec::new();
    write_frame(&mut excess_open, &open_frame(false, 4097)).map_err(|e| format!("{e:?}"))?;
    let mut out = Vec::new();
    assert_eq!(
        serve::<StubEngine>(&invocation, &mut Cursor::new(excess_open), &mut out),
        Err(2)
    );
    let mut early_finish = Vec::new();
    for frame in [open_frame(false, 3), run_frame(1, 1), finish_frame(2)] {
        write_frame(&mut early_finish, &frame).map_err(|e| format!("{e:?}"))?;
    }
    let mut out2 = Vec::new();
    // When: the shared session loop serves the partial-FINISH plain train session.
    let partial_result =
        serve::<StubEngine>(&invocation, &mut Cursor::new(early_finish), &mut out2);
    // Then: plain train refuses both excess OPEN work limit and partial FINISH with exit 2.
    assert_eq!(partial_result, Err(2));
    fs::remove_dir_all(&root)?;
    Ok(())
}
