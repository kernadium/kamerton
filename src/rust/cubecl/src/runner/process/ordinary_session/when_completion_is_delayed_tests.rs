//! Delayed-completion controls on CubeCL's shipping framed session path (`train` and `forward`).

use super::{
    CubeClSession, OperationFailure, PreparedForward, PreparedState, PreparedTrain, exit,
    prepared_failure, route, train_application, verb_publication, work_limit,
};
use crate::dump_state;
use crate::engine::{CubeClRuntimeRoute, completion::CubeClCompletionPrimitive, initialize};
use crate::runner::process::forward_request;
use crate::runner::process::graph_tensors::binary32_record;
use crate::runner::process::resident_train::{
    TrainCaptureContext,
    when_prepared_train_runs_tests::{encode_pair, initialize_entries},
};
use crate::runner::when_training_payloads_remain_resident_tests::configuration as resident_configuration;
use cubecl::bytes::Bytes;
use cubecl::cpu::CpuDevice;
use cubecl::prelude::*;
use cubecl::server::Handle;
use kamerton_configuration::{
    AdmittedConfiguration, AuthenticatedInitializationInput, ConfigurationRecord, OptimizerVariant,
    WorkloadConfiguration, serialize_configuration,
};
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue, TensorShape};
use kamerton_cryptography::sha256_hex;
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
        train_sequence::{
            self, TrainAdmissionSurface, TrainWork,
            test_fixtures::{PROTOCOL, TENSORPACK},
        },
    },
};
use kamerton_runner_support::{
    OrdinaryRequest, RunnerInvocation,
    ordinary_session::{Open, SessionError, SessionWorkMode},
};
use kamerton_tensorpack::encode_tensorpack;
use std::{error::Error, path::Path, sync::Arc};

type StagedInput = (String, (&'static str, &'static str), Vec<u8>);

/// Injected CubeCL completion primitive delaying when `Client::read` / `Client::read_one`
/// resolve without changing the shipping wait/ack path in `phase_status.rs` or `graph_support.rs`.
struct DelayedCubeClCompletion {
    hook: CompletionGateHook,
}

impl CubeClCompletionPrimitive for DelayedCubeClCompletion {
    fn read_handles(&self, client: &Client, handles: Vec<Handle>) -> Result<Vec<Bytes>, String> {
        let _ = self.hook.wait_until_released();
        client.read(handles).map_err(|error| error.to_string())
    }

    fn read_prediction(&self, client: &Client, handle: Handle) -> Result<Bytes, String> {
        let _ = self.hook.wait_until_released();
        client.read_one(handle).map_err(|error| error.to_string())
    }
}

fn prepare_delayed_cubecl(
    request_path: &Path,
    request: &EngineRequest,
    open_work_limit: usize,
    hook: Option<CompletionGateHook>,
) -> Result<PreparedState, OperationFailure> {
    train_sequence::admit_open_work_limit(request_path, request, open_work_limit)
        .map_err(OperationFailure::from_host)?;
    let roles = request
        .inputs()
        .iter()
        .map(|input| input.name())
        .collect::<Vec<_>>();
    let inputs =
        kamerton_host_runner::request_roles::forward_request::authenticate_captured_inputs(
            request_path,
            request,
            &roles,
        )
        .map_err(OperationFailure::from_host)?;
    let device = cubecl::Device::Cpu(CpuDevice);
    let mut prepared = if request.verb() == "train" {
        let admission = train_sequence::admit_for_surface(request, TrainAdmissionSurface::Session)
            .map_err(OperationFailure::usage)?;
        let work = TrainWork::for_session(request, &inputs, admission.steps.len())
            .map_err(OperationFailure::from_host)?;
        let train_inputs = train_application::admit_inputs(
            request,
            &inputs,
            &admission.configuration,
            admission.steps,
        )?;
        let mut source = None;
        PreparedState::Train(Box::new(PreparedTrain::capture(
            &device,
            TrainCaptureContext {
                route: CubeClRuntimeRoute::CpuDiagnostic,
                request,
                authenticated: &inputs,
            },
            admission.configuration,
            train_inputs,
            work,
            &mut source,
        )?))
    } else {
        let configuration =
            match forward_request::admit(request).map_err(OperationFailure::usage)? {
                forward_request::ForwardAdmission::Sequence(configuration) => configuration,
                forward_request::ForwardAdmission::Single(_) => {
                    return Err(OperationFailure::usage("resident sequence required"));
                }
            };
        PreparedState::Forward(Box::new(PreparedForward::new_on_device(
            &device,
            CubeClRuntimeRoute::CpuDiagnostic,
            request,
            &inputs,
            &configuration,
            SessionWorkMode::PositivePrefix,
        )?))
    };
    if work_limit(&prepared) != open_work_limit {
        return Err(prepared_failure(
            &prepared,
            OperationFailure::usage("prepared work limit differs"),
        ));
    }
    if let Some(hook) = hook {
        let primitive = Arc::new(DelayedCubeClCompletion { hook });
        match &mut prepared {
            PreparedState::Forward(forward) => forward.set_completion_primitive(primitive),
            PreparedState::Train(train) => train.set_completion_primitive(primitive),
        }
    }
    Ok(prepared)
}

/// Normal CubeCL session engine executing shipped `PreparedTrain` and `PreparedForward` owners
/// on CubeCL's CPU diagnostic runtime with `DelayedCubeClCompletion` injected into the engine.
struct CubeClDelayedSession;

impl SessionEngine for CubeClDelayedSession {
    type Failure = OperationFailure;
    type Prepared = PreparedState;

    fn control_failure(error: SessionError) -> OperationFailure {
        CubeClSession::control_failure(error)
    }

    fn prepared_control_failure(prepared: &PreparedState, error: SessionError) -> OperationFailure {
        CubeClSession::prepared_control_failure(prepared, error)
    }

    fn accepts_verb(verb: &str) -> bool {
        CubeClSession::accepts_verb(verb)
    }

    fn handles(request: &EngineRequest) -> bool {
        CubeClSession::handles(request)
    }

    fn prepare(
        invocation: &RunnerInvocation,
        request: &EngineRequest,
        open: &Open,
    ) -> Result<(PreparedState, ProtocolJsonValue), OperationFailure> {
        let prepared = prepare_delayed_cubecl(
            invocation.request_path(),
            request,
            open.work_limit,
            current_completion_gate(),
        )?;
        Ok((prepared, ProtocolJsonValue::Null))
    }

    fn publish_success(
        ordinary: OrdinaryRequest<'_>,
        product: <PreparedState as PreparedSession>::Product,
    ) -> Result<u8, u8> {
        let (members, provenance) = product;
        let _receipt = kamerton_runner_support::publish_success_hashed_members(
            ordinary.request,
            ordinary.request_sha256,
            ordinary.plan,
            members,
            provenance,
            (ordinary.request.requested_execution().engine_id(), |_| true),
        )
        .map_err(|_| 4_u8)?;
        Ok(0)
    }

    fn publish_failure(ordinary: OrdinaryRequest<'_>, failure: OperationFailure) -> Result<u8, u8> {
        exit(verb_publication::publish_failure(
            ordinary.request,
            ordinary.request_sha256,
            ordinary.plan,
            route(ordinary.request),
            failure,
        ))
    }
}

/// Negative-control mutation detaching the real shipping CubeCL `PreparedState` (with the exact
/// same `DelayedCubeClCompletion` primitive injected) onto a background thread before `RUN` ACK.
struct DetachedCubeClSession;

impl SessionEngine for DetachedCubeClSession {
    type Failure = OperationFailure;
    type Prepared = DetachedPrepared<OperationFailure>;

    fn control_failure(error: SessionError) -> OperationFailure {
        CubeClSession::control_failure(error)
    }

    fn accepts_verb(verb: &str) -> bool {
        CubeClSession::accepts_verb(verb)
    }

    fn handles(request: &EngineRequest) -> bool {
        CubeClSession::handles(request)
    }

    fn prepare(
        invocation: &RunnerInvocation,
        request: &EngineRequest,
        open: &Open,
    ) -> Result<(DetachedPrepared<OperationFailure>, ProtocolJsonValue), OperationFailure> {
        let request_path = invocation.request_path().to_path_buf();
        let request = request.clone();
        let open_work_limit = open.work_limit;
        let hook = current_completion_gate();
        let prepared = DetachedPrepared::spawn(
            move || prepare_delayed_cubecl(&request_path, &request, open_work_limit, hook),
            || OperationFailure::failed("detached CubeCL worker exited before readiness"),
        )?;
        Ok((prepared, ProtocolJsonValue::Null))
    }

    fn publish_success(_ordinary: OrdinaryRequest<'_>, _product: ()) -> Result<u8, u8> {
        Ok(0)
    }

    fn publish_failure(ordinary: OrdinaryRequest<'_>, failure: OperationFailure) -> Result<u8, u8> {
        CubeClDelayedSession::publish_failure(ordinary, failure)
    }
}

fn cyclic_cubecl_train_fixture() -> Result<(AdmittedConfiguration, Vec<StagedInput>), Box<dyn Error>>
{
    let (configuration, entries) =
        initialize_entries(OptimizerVariant::AdamW32, "fp32", "mean_squared_error")?;
    let pair0 = encode_pair(&configuration, 0)?;
    let pair1 = encode_pair(&configuration, 1)?;
    let input_files = cyclic_train_input_files(entries, pair0, pair1);
    Ok((configuration, input_files))
}

#[test]
fn should_hold_run_ack_until_completion_when_cubecl_train_session_sync_is_delayed()
-> Result<(), Box<dyn Error>> {
    // Given: a real cyclic CubeCL training session with a delayed CubeClCompletionPrimitive
    // injected into the shipping StatusBatch::finish_with_completion -> Client::read path.
    let (configuration, input_files) = cyclic_cubecl_train_fixture()?;
    let spec = cyclic_train_spec("cubecl-delayed-train", &configuration, &input_files);
    let (controller, hook) = completion_gate_pair();

    // When: the shipping framed session driver executes OPEN -> RUN(2) -> FINISH while delaying
    // resolution of Client::read(handles) inside the injected CubeClCompletionPrimitive.
    // Then: RUN ACK stays strictly pending with zero published files across both holds, arrives
    // only after completion resolves, and FINISH commits all 4 artifacts and a success report.
    verify_delayed_completion_session::<CubeClDelayedSession, _, _>(&spec, controller, move || {
        install_completion_gate(hook)
    })
}

#[test]
fn should_fail_control_when_cubecl_train_completion_wait_is_detached() -> Result<(), Box<dyn Error>>
{
    // Given: the same real cyclic CubeCL training session and DelayedCubeClCompletion primitive,
    // mutated only to detach the shared completion wait before emitting RUN ACK.
    let (configuration, input_files) = cyclic_cubecl_train_fixture()?;
    let spec = cyclic_train_spec("cubecl-detached-train", &configuration, &input_files);
    let (controller, hook) = completion_gate_pair();

    // When: the existing delayed-completion control drives OPEN -> RUN(2) expecting 2 awaited holds.
    let error = verify_delayed_completion_session::<DetachedCubeClSession, _, _>(
        &spec,
        controller,
        move || install_completion_gate(hook),
    )
    .err()
    .ok_or("detached CubeCL completion wait must fail the delayed-completion control")?;

    // Then: the control fails because RUN ACK arrives while DelayedCubeClCompletion is still held.
    assert!(
        error.to_string().contains("RUN ACK arrived early"),
        "unexpected CubeCL detached-wait error: {error}"
    );
    Ok(())
}

#[test]
fn should_hold_run_ack_until_completion_when_cubecl_forward_session_sync_is_delayed()
-> Result<(), Box<dyn Error>> {
    // Given: a real CubeCL resident forward sequence session with a delayed
    // CubeClCompletionPrimitive injected into the shipping publish_prediction -> Client::read_one path.
    let base = resident_configuration(2, OptimizerVariant::AdamW32, "fp32", "mean_squared_error")?;
    let forward_record = ConfigurationRecord::new(
        *base.model_configuration(),
        None,
        base.execution_configuration().clone(),
        Some(WorkloadConfiguration::new(1, None)?),
    );
    let forward_bytes = serialize_configuration(&forward_record)?;
    let configuration = AdmittedConfiguration::admit(
        &forward_bytes,
        forward_bytes.len() as u64,
        &sha256_hex(&forward_bytes),
    )?;
    let seed_bytes = br#"{"parameter_seed":"0x0000000000000123"}"#;
    let seed = AuthenticatedInitializationInput::admit(
        seed_bytes,
        seed_bytes.len() as u64,
        &sha256_hex(seed_bytes),
    )?;
    let init_record = ConfigurationRecord::new(
        *base.model_configuration(),
        None,
        base.execution_configuration().clone(),
        None,
    );
    let init_bytes = serialize_configuration(&init_record)?;
    let init_configuration = AdmittedConfiguration::admit(
        &init_bytes,
        init_bytes.len() as u64,
        &sha256_hex(&init_bytes),
    )?;
    let device = cubecl::Device::Cpu(CpuDevice);
    let engine = initialize(&device, &init_configuration, &seed)?;
    let parameters = dump_state(&engine)?.into_parts().0;
    let shape = TensorShape::new(&[1, 2])?;
    let mut input_files = vec![
        ("parameters".to_owned(), TENSORPACK, parameters),
        (
            forward_sequence::CONTROL_ROLE.to_owned(),
            PROTOCOL,
            br#"{"forward_count":4,"schema":"kamerton.forward-sequence-control/v1"}"#.to_vec(),
        ),
    ];
    for (ordinal, values) in [[0.25_f32, -0.5], [-0.5, 0.75]].into_iter().enumerate() {
        let pack = encode_tensorpack(vec![
            binary32_record("input", &shape, &values).map_err(|failure| failure.message)?,
        ])?;
        input_files.push((format!("step_{ordinal:08}_input"), TENSORPACK, pack));
    }
    let spec = DelayedSessionSpec {
        verb: "forward",
        request_id: "cubecl-delayed-forward",
        configuration: &configuration,
        input_files: &input_files,
        expected_outputs: &[("output", TENSORPACK)],
        work_limit: 4,
        run_count: 2,
        expected_holds: 2,
    };
    let (controller, hook) = completion_gate_pair();

    // When: the shipping framed session driver executes OPEN -> RUN(2) -> FINISH while delaying
    // resolution of Client::read_one(handle) inside publish_prediction -> read_checked_with.
    // Then: RUN ACK stays strictly pending with zero published files across both holds, arrives
    // only after completion resolves, and FINISH commits output.bin and a success report.
    verify_delayed_completion_session::<CubeClDelayedSession, _, _>(&spec, controller, move || {
        install_completion_gate(hook)
    })
}
