//! Delayed-completion controls on Burn's shipping framed session path (`train` and `forward`).

use super::{BurnSession, PreparedState, SessionFailure, admit, prepare_authenticated};
use crate::engine::completion::BurnCompletionPrimitive;
use crate::process::forward_sequence::when_actual_sequence_is_executed_tests::bf16_cpu_parameters_fixture;
use crate::process::train::train_test_fixtures::{initialize_artifacts, step_pair_packs};
use burn::tensor::{ExecutionError, TensorData, Transaction};
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant};
use kamerton_contracts::v1::{ElementDataType, EngineRequest, ProtocolJsonValue};
use kamerton_host_runner::{
    ordinary_session::{
        PreparedSession, SessionEngine,
        delayed_completion::{
            CompletionGateHook, DelayedSessionSpec, DetachedPrepared, completion_gate_pair,
            current_completion_gate, cyclic_train_input_files, cyclic_train_spec,
            install_completion_gate, verify_delayed_completion_session,
        },
    },
    request_roles::{
        forward_sequence,
        train_sequence::test_fixtures::{PROTOCOL, TENSORPACK},
    },
};
use kamerton_runner_support::{
    OrdinaryRequest, RunnerInvocation,
    ordinary_session::{Open, SessionError},
};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::{error::Error, path::Path, sync::Arc};

type StagedInput = (String, (&'static str, &'static str), Vec<u8>);

/// Injected Burn completion primitive delaying when `Transaction::try_execute()` resolves
/// without changing the shipping wait/ack code path in `optimizer.rs` or `graph_forward.rs`.
struct DelayedBurnCompletion {
    hook: CompletionGateHook,
}

impl BurnCompletionPrimitive for DelayedBurnCompletion {
    fn complete_transaction(
        &self,
        transaction: Transaction,
    ) -> Result<Vec<TensorData>, ExecutionError> {
        let _ = self.hook.wait_until_released();
        transaction.try_execute()
    }
}

fn prepare_delayed_burn(
    request_path: &Path,
    request: &EngineRequest,
    work_limit: usize,
    hook: Option<CompletionGateHook>,
) -> Result<(PreparedState, ProtocolJsonValue), SessionFailure> {
    let configuration = admit(request)?;
    let (mut prepared, source) = prepare_authenticated(
        request_path,
        request,
        work_limit,
        configuration,
        ProtocolJsonValue::Null,
    )?;
    if let Some(hook) = hook {
        prepared.set_completion_primitive(Arc::new(DelayedBurnCompletion { hook }));
    }
    Ok((prepared, source))
}

/// Normal Burn session engine reusing `prepare_authenticated`, `PreparedState`, and publication
/// while injecting `DelayedBurnCompletion` into the shipping engine's completion slot.
struct BurnDelayedSession;

impl SessionEngine for BurnDelayedSession {
    type Failure = SessionFailure;
    type Prepared = PreparedState;

    fn control_failure(error: SessionError) -> SessionFailure {
        BurnSession::control_failure(error)
    }

    fn prepared_control_failure(prepared: &PreparedState, error: SessionError) -> SessionFailure {
        BurnSession::prepared_control_failure(prepared, error)
    }

    fn accepts_verb(verb: &str) -> bool {
        BurnSession::accepts_verb(verb)
    }

    fn handles(request: &EngineRequest) -> bool {
        BurnSession::handles(request)
    }

    fn prepare(
        invocation: &RunnerInvocation,
        request: &EngineRequest,
        open: &Open,
    ) -> Result<(PreparedState, ProtocolJsonValue), SessionFailure> {
        prepare_delayed_burn(
            invocation.request_path(),
            request,
            open.work_limit,
            current_completion_gate(),
        )
    }

    fn publish_success(
        ordinary: OrdinaryRequest<'_>,
        product: <PreparedState as PreparedSession>::Product,
    ) -> Result<u8, u8> {
        BurnSession::publish_success(ordinary, product)
    }

    fn publish_failure(ordinary: OrdinaryRequest<'_>, failure: SessionFailure) -> Result<u8, u8> {
        BurnSession::publish_failure(ordinary, failure)
    }
}

/// Negative-control mutation detaching the real shipping Burn `PreparedState` (with the exact same
/// `DelayedBurnCompletion` primitive injected) onto a background thread before acknowledging `RUN`.
struct DetachedBurnSession;

impl SessionEngine for DetachedBurnSession {
    type Failure = SessionFailure;
    type Prepared = DetachedPrepared<SessionFailure>;

    fn control_failure(error: SessionError) -> SessionFailure {
        BurnSession::control_failure(error)
    }

    fn accepts_verb(verb: &str) -> bool {
        BurnSession::accepts_verb(verb)
    }

    fn handles(request: &EngineRequest) -> bool {
        BurnSession::handles(request)
    }

    fn prepare(
        invocation: &RunnerInvocation,
        request: &EngineRequest,
        open: &Open,
    ) -> Result<(DetachedPrepared<SessionFailure>, ProtocolJsonValue), SessionFailure> {
        let request_path = invocation.request_path().to_path_buf();
        let request = request.clone();
        let work_limit = open.work_limit;
        let hook = current_completion_gate();
        let prepared = DetachedPrepared::spawn(
            move || {
                prepare_delayed_burn(&request_path, &request, work_limit, hook)
                    .map(|(prepared, _)| prepared)
            },
            || (1_u8, "detached Burn worker exited before readiness".into()).into(),
        )?;
        Ok((prepared, ProtocolJsonValue::Null))
    }

    fn publish_success(_ordinary: OrdinaryRequest<'_>, _product: ()) -> Result<u8, u8> {
        Ok(0)
    }

    fn publish_failure(ordinary: OrdinaryRequest<'_>, failure: SessionFailure) -> Result<u8, u8> {
        BurnSession::publish_failure(ordinary, failure)
    }
}

fn cyclic_burn_train_fixture() -> Result<(AdmittedConfiguration, Vec<StagedInput>), Box<dyn Error>>
{
    let artifacts = initialize_artifacts(
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        "mean_squared_error",
        "bf16",
    )?;
    let pair0 = step_pair_packs(&artifacts.configuration, 0)?;
    let pair1 = step_pair_packs(&artifacts.configuration, 1)?;
    let input_files = cyclic_train_input_files(artifacts.entries, pair0, pair1);
    Ok((artifacts.configuration, input_files))
}

#[test]
fn should_hold_run_ack_until_completion_when_burn_train_session_sync_is_delayed()
-> Result<(), Box<dyn Error>> {
    // Given: a real cyclic Burn training session (BF16 + hybrid blockwise q8) with a delayed
    // BurnCompletionPrimitive injected into the shipping BurnOptimizerStepPort::complete path.
    let (configuration, input_files) = cyclic_burn_train_fixture()?;
    let spec = cyclic_train_spec("burn-delayed-train", &configuration, &input_files);
    let (controller, hook) = completion_gate_pair();

    // When: the shipping framed session driver executes OPEN -> RUN(2) -> FINISH while delaying
    // resolution of Transaction::try_execute() inside the injected BurnCompletionPrimitive.
    // Then: RUN ACK stays strictly pending with zero published files across both holds, arrives
    // only after completion resolves, and FINISH commits all 4 artifacts and a success report.
    verify_delayed_completion_session::<BurnDelayedSession, _, _>(&spec, controller, move || {
        install_completion_gate(hook)
    })
}

#[test]
fn should_fail_control_when_burn_train_completion_wait_is_detached() -> Result<(), Box<dyn Error>> {
    // Given: the same real cyclic Burn training session and DelayedBurnCompletion primitive,
    // mutated only to detach the shared completion wait before emitting RUN ACK.
    let (configuration, input_files) = cyclic_burn_train_fixture()?;
    let spec = cyclic_train_spec("burn-detached-train", &configuration, &input_files);
    let (controller, hook) = completion_gate_pair();

    // When: the existing delayed-completion control drives OPEN -> RUN(2) expecting 2 awaited holds.
    let error = verify_delayed_completion_session::<DetachedBurnSession, _, _>(
        &spec,
        controller,
        move || install_completion_gate(hook),
    )
    .err()
    .ok_or("detached Burn completion wait must fail the delayed-completion control")?;

    // Then: the control fails because RUN ACK arrives while DelayedBurnCompletion is still held.
    assert!(
        error.to_string().contains("RUN ACK arrived early"),
        "unexpected Burn detached-wait error: {error}"
    );
    Ok(())
}

#[test]
fn should_hold_run_ack_until_completion_when_burn_forward_session_sync_is_delayed()
-> Result<(), Box<dyn Error>> {
    // Given: a real Burn resident forward sequence session (BF16) with a delayed
    // BurnCompletionPrimitive injected into the shipping graph_forward::prepare path.
    let (configuration, _engine, parameters) = bf16_cpu_parameters_fixture()?;
    let batches = [[0.25_f32, -0.5, 0.75, 1.0], [-0.5, 0.75, 1.0, -0.25]];
    let mut input_files = vec![
        ("parameters".to_owned(), TENSORPACK, parameters),
        (
            forward_sequence::CONTROL_ROLE.to_owned(),
            PROTOCOL,
            br#"{"forward_count":4,"schema":"kamerton.forward-sequence-control/v1"}"#.to_vec(),
        ),
    ];
    for (ordinal, values) in batches.into_iter().enumerate() {
        let pack = encode_tensorpack(vec![TensorRecord::new(
            TensorName::parse("input")?,
            ElementDataType::Binary32,
            vec![2, 2],
            values.into_iter().flat_map(f32::to_le_bytes).collect(),
        )?])?;
        input_files.push((format!("step_{ordinal:08}_input"), TENSORPACK, pack));
    }
    let spec = DelayedSessionSpec {
        verb: "forward",
        request_id: "burn-delayed-forward",
        configuration: &configuration,
        input_files: &input_files,
        expected_outputs: &[("output", TENSORPACK)],
        work_limit: 4,
        run_count: 2,
        expected_holds: 2,
    };
    let (controller, hook) = completion_gate_pair();

    // When: the shipping framed session driver executes OPEN -> RUN(2) -> FINISH while delaying
    // resolution of Transaction::try_execute() inside graph_forward::prepare.
    // Then: RUN ACK stays strictly pending with zero published files across both holds, arrives
    // only after completion resolves, and FINISH commits output.bin and a success report.
    verify_delayed_completion_session::<BurnDelayedSession, _, _>(&spec, controller, move || {
        install_completion_gate(hook)
    })
}
