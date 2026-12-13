//! Negative controls proving bypassed, detached, or extra completion waits fail cleanly.

use super::{
    PreparedSession, SessionEngine,
    delayed_completion::{
        CompletionGateHook, DelayedSessionSpec, DetachedPrepared, completion_gate_pair,
        current_completion_gate, install_completion_gate,
        verify_delayed_completion_session_with_timeouts,
    },
};
use crate::{
    operation_error::OperationFailure, request_roles::train_sequence::test_fixtures::TENSORPACK,
};
use kamerton_configuration::{
    AdmittedConfiguration,
    test_support::{TRAINING, TRAINING_SHA256},
};
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_runner_support::{
    OrdinaryRequest, RunnerInvocation,
    ordinary_session::{Open, SessionError},
};
use std::{
    cell::Cell,
    error::Error,
    fs,
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
enum StubCompletionBehavior {
    Bypass,
    Detach,
    ExtraHold,
}

std::thread_local! {
    static STUB_BEHAVIOR: Cell<StubCompletionBehavior> = const { Cell::new(StubCompletionBehavior::Bypass) };
}

struct StubBehaviorGuard;

impl Drop for StubBehaviorGuard {
    fn drop(&mut self) {
        STUB_BEHAVIOR.with(|behavior| behavior.set(StubCompletionBehavior::Bypass));
    }
}

fn install_stub_behavior(behavior: StubCompletionBehavior) -> StubBehaviorGuard {
    STUB_BEHAVIOR.with(|slot| slot.set(behavior));
    StubBehaviorGuard
}

struct StubAwaitedPrepared {
    completed: usize,
    holds_offset: usize,
    hook: Option<CompletionGateHook>,
}

impl PreparedSession for StubAwaitedPrepared {
    type Product = ();
    type Failure = OperationFailure;

    fn run(&mut self, count: usize) -> Result<u64, OperationFailure> {
        if let Some(hook) = &self.hook {
            for _ in 0..count + self.holds_offset {
                let _ = hook.wait_until_released();
            }
        }
        self.completed += count;
        Ok(self.completed as u64)
    }

    fn finish(self) -> Result<(), OperationFailure> {
        Ok(())
    }
}

enum StubDelayedPrepared {
    Direct(StubAwaitedPrepared),
    Detached(DetachedPrepared<OperationFailure>),
}

impl PreparedSession for StubDelayedPrepared {
    type Product = ();
    type Failure = OperationFailure;

    fn run(&mut self, count: usize) -> Result<u64, OperationFailure> {
        match self {
            Self::Direct(prepared) => prepared.run(count),
            Self::Detached(prepared) => prepared.run(count),
        }
    }

    fn finish(self) -> Result<(), OperationFailure> {
        match self {
            Self::Direct(prepared) => prepared.finish(),
            Self::Detached(prepared) => prepared.finish(),
        }
    }
}

struct StubDelayedEngine;

impl SessionEngine for StubDelayedEngine {
    type Failure = OperationFailure;
    type Prepared = StubDelayedPrepared;

    fn control_failure(error: SessionError) -> OperationFailure {
        error.into()
    }

    fn accepts_verb(verb: &str) -> bool {
        verb == "train"
    }

    fn handles(request: &EngineRequest) -> bool {
        request.verb() == "train"
    }

    fn prepare(
        _invocation: &RunnerInvocation,
        _request: &EngineRequest,
        _open: &Open,
    ) -> Result<(StubDelayedPrepared, ProtocolJsonValue), OperationFailure> {
        let hook = current_completion_gate();
        let prepared = match STUB_BEHAVIOR.with(Cell::get) {
            StubCompletionBehavior::Bypass => StubDelayedPrepared::Direct(StubAwaitedPrepared {
                completed: 0,
                holds_offset: 0,
                hook: None,
            }),
            StubCompletionBehavior::ExtraHold => StubDelayedPrepared::Direct(StubAwaitedPrepared {
                completed: 0,
                holds_offset: 1,
                hook,
            }),
            StubCompletionBehavior::Detach => {
                let detached = DetachedPrepared::spawn(
                    move || {
                        Ok(StubAwaitedPrepared {
                            completed: 0,
                            holds_offset: 0,
                            hook,
                        })
                    },
                    || OperationFailure::failed("detached stub worker exited early"),
                )?;
                StubDelayedPrepared::Detached(detached)
            }
        };
        Ok((prepared, ProtocolJsonValue::Null))
    }

    fn publish_success(ordinary: OrdinaryRequest<'_>, _product: ()) -> Result<u8, u8> {
        let outputs_dir = ordinary.invocation.report_path().parent().ok_or(4_u8)?;
        fs::write(outputs_dir.join("next_parameters.bin"), b"ok").map_err(|_| 4_u8)?;
        fs::write(
            ordinary.invocation.report_path(),
            br#"{"status":"success","exit_code":0}"#,
        )
        .map_err(|_| 4_u8)?;
        Ok(0)
    }

    fn publish_failure(
        ordinary: OrdinaryRequest<'_>,
        _failure: OperationFailure,
    ) -> Result<u8, u8> {
        let _ = fs::write(
            ordinary.invocation.report_path(),
            br#"{"status":"failed","exit_code":4}"#,
        );
        Err(4)
    }
}

fn run_negative_control(
    request_id: &str,
    behavior: StubCompletionBehavior,
    hold_timeout: Duration,
    frame_read_timeout: Duration,
) -> Result<(), Box<dyn Error>> {
    let configuration =
        AdmittedConfiguration::admit(TRAINING, TRAINING.len() as u64, &TRAINING_SHA256)?;
    let input_files = vec![("parameters".to_owned(), TENSORPACK, b"stub".to_vec())];
    let spec = DelayedSessionSpec {
        verb: "train",
        request_id,
        configuration: &configuration,
        input_files: &input_files,
        expected_outputs: &[("next_parameters", TENSORPACK)],
        work_limit: 2,
        run_count: 2,
        expected_holds: 2,
    };
    let (controller, hook) = completion_gate_pair();
    verify_delayed_completion_session_with_timeouts::<StubDelayedEngine, _, _>(
        &spec,
        controller,
        move || {
            (
                install_stub_behavior(behavior),
                install_completion_gate(hook),
            )
        },
        hold_timeout,
        frame_read_timeout,
    )
}

#[test]
fn should_fail_control_when_session_bypasses_completion_operation_before_run_ack()
-> Result<(), Box<dyn Error>> {
    // Given: a session returning RUN ACK without invoking any completion primitive.
    // When: the delayed-completion session verifier drives OPEN -> RUN(2) expecting 2 holds.
    let started = Instant::now();
    let error = run_negative_control(
        "negative-bypass",
        StubCompletionBehavior::Bypass,
        Duration::from_secs(5),
        Duration::from_secs(2),
    )
    .err()
    .ok_or("bypassed completion wait must fail the delayed-completion control")?;

    // Then: the verifier fails promptly on early RUN ACK before hold 0 is entered.
    assert!(
        error
            .to_string()
            .contains("RUN ACK arrived early before completion hold 0 was entered"),
        "unexpected bypass failure message: {error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "bypassed wait took too long: {:?}",
        started.elapsed()
    );
    Ok(())
}

#[test]
fn should_fail_control_when_session_detaches_completion_wait_before_run_ack()
-> Result<(), Box<dyn Error>> {
    // Given: a session detaching a real blocking completion wait onto a background thread.
    // When: the delayed-completion session verifier drives OPEN -> RUN(2) expecting 2 awaited holds.
    let started = Instant::now();
    let error = run_negative_control(
        "negative-detach",
        StubCompletionBehavior::Detach,
        Duration::from_secs(5),
        Duration::from_secs(2),
    )
    .err()
    .ok_or("detached completion wait must fail the delayed-completion control")?;

    // Then: the verifier detects the early RUN ACK while the completion primitive is still held.
    assert!(
        error.to_string().contains("RUN ACK arrived early"),
        "unexpected detach failure message: {error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "detached wait took too long: {:?}",
        started.elapsed()
    );
    Ok(())
}

#[test]
fn should_fail_within_deadline_when_an_unexpected_extra_completion_hold_occurs()
-> Result<(), Box<dyn Error>> {
    // Given: a session invoking 3 completion holds during RUN(2) when only 2 holds are expected.
    // When: the verifier bounds frame reads with a 200ms deadline after releasing the 2 expected holds.
    let started = Instant::now();
    let error = run_negative_control(
        "negative-extra-hold",
        StubCompletionBehavior::ExtraHold,
        Duration::from_secs(5),
        Duration::from_millis(200),
    )
    .err()
    .ok_or("unexpected extra completion hold must fail within the read deadline")?;

    // Then: the verifier times out cleanly on RUN ACK, aborts the stranded hold, and joins promptly.
    assert!(
        error.to_string().contains("timed out"),
        "unexpected extra-hold failure message: {error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "extra-hold control hung beyond deadline: {:?}",
        started.elapsed()
    );
    Ok(())
}
