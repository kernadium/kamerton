//! CubeCL-owned admission, resident state and publication behind the shared session driver.

use super::{
    DispatchRoute, dispatch, forward_sequence::PreparedForward,
    operation_failure::OperationFailure, resident_train::PreparedTrain, train_application,
    verb_publication,
};
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_host_runner::ordinary_session::{
    PreparedOperation, PreparedSession, SessionEngine, SessionPrepareContext,
    admit_session_forward_sequence, handles_forward_or_train, prepare_session_state,
    process_exit_code as exit,
};
use kamerton_runner_support::{
    OrdinaryRequest, RunnerInvocation, SourceContext,
    ordinary_session::{Open, SessionError, SessionWorkMode},
};
use std::ffi::OsString;

pub(super) fn run(arguments: Vec<OsString>, source: Option<SourceContext>) -> u8 {
    kamerton_host_runner::ordinary_session::run::<CubeClSession>(arguments, source)
}

struct CubeClSession;

type PreparedState = PreparedOperation<PreparedForward, PreparedTrain>;

fn work_limit(prepared: &PreparedState) -> usize {
    match prepared {
        PreparedState::Forward(prepared) => prepared.work_limit(),
        PreparedState::Train(prepared) => prepared.work_limit(),
    }
}

fn prepared_failure(prepared: &PreparedState, failure: OperationFailure) -> OperationFailure {
    match prepared {
        PreparedState::Forward(_) => failure,
        PreparedState::Train(prepared) => prepared.failure(failure),
    }
}

impl SessionEngine for CubeClSession {
    type Failure = OperationFailure;
    type Prepared = PreparedState;

    fn control_failure(error: SessionError) -> OperationFailure {
        OperationFailure::from_host(error.into())
    }

    fn prepared_control_failure(prepared: &PreparedState, error: SessionError) -> OperationFailure {
        prepared_failure(prepared, Self::control_failure(error))
    }

    fn handles(request: &EngineRequest) -> bool {
        handles_forward_or_train(request)
            && super::request_semantics::validate_envelope(request).is_ok()
    }

    fn prepare(
        invocation: &RunnerInvocation,
        request: &EngineRequest,
        open: &Open,
    ) -> Result<(PreparedState, ProtocolJsonValue), OperationFailure> {
        let selection = dispatch::dispatch_session(request, |selection| selection)
            .map_err(OperationFailure::usage)?;
        let roles = super::application::captured_session_roles(request, selection);
        prepare_session_state(
            SessionPrepareContext {
                invocation,
                request,
                open,
                engine_id: "rust_cubecl",
                roles: &roles,
            },
            OperationFailure::from_host,
            |inputs| {
                if request.verb() == "train" {
                    let mut source = None;
                    Ok(PreparedState::Train(Box::new(
                        train_application::prepare_resident_session(
                            request,
                            inputs,
                            selection.resolved_execution(),
                            &mut source,
                        )?,
                    )))
                } else {
                    prepare_forward(request, inputs, selection.resolved_execution())
                }
            },
            work_limit,
            |prepared, failure| prepared_failure(prepared, OperationFailure::from_host(failure)),
        )
    }

    fn publish_success(
        ordinary: OrdinaryRequest<'_>,
        product: <PreparedState as PreparedSession>::Product,
    ) -> Result<u8, u8> {
        exit(verb_publication::publish_outcome(
            ordinary.request,
            ordinary.request_sha256,
            ordinary.plan,
            route(ordinary.request),
            Ok(product),
        ))
    }

    fn publish_failure(ordinary: OrdinaryRequest<'_>, failure: OperationFailure) -> Result<u8, u8> {
        if let Err(error) = dispatch::dispatch_session(ordinary.request, |selection| selection) {
            return exit(super::application::publish_usage_report(ordinary, error));
        }
        exit(verb_publication::publish_failure(
            ordinary.request,
            ordinary.request_sha256,
            ordinary.plan,
            route(ordinary.request),
            failure,
        ))
    }
}

fn prepare_forward(
    request: &EngineRequest,
    inputs: &super::artifact_authentication::AuthenticatedInputs,
    runtime_route: crate::engine::CubeClRuntimeRoute,
) -> Result<PreparedState, OperationFailure> {
    let configuration =
        admit_session_forward_sequence(request).map_err(OperationFailure::from_host)?;
    Ok(PreparedState::Forward(Box::new(PreparedForward::new(
        request,
        inputs,
        &configuration,
        runtime_route,
        SessionWorkMode::PositivePrefix,
    )?)))
}

fn route(request: &EngineRequest) -> DispatchRoute {
    if request.verb() == "train" {
        DispatchRoute::Train
    } else {
        DispatchRoute::Forward
    }
}

#[cfg(test)]
mod when_completion_is_delayed_tests;
