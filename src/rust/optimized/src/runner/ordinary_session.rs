//! Optimized resident state and ordinary report callbacks for the family session driver.

use super::{
    admission, publication,
    resident_prediction::{self, PreparedForward},
    training::resident_sequence::PreparedTrain,
};
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_host_runner::{
    operation_error::OperationFailure,
    ordinary_session::{PreparedOperation, SessionEngine, authenticate_process_source},
};
use kamerton_runner_support::{
    OrdinaryRequest, RunnerInvocation, SourceContext,
    ordinary_session::{Open, SessionError, SessionWorkMode},
};
use std::ffi::OsString;

pub(super) fn run(arguments: Vec<OsString>, source: Option<SourceContext>) -> u8 {
    kamerton_host_runner::ordinary_session::run::<OptimizedSession>(arguments, source)
}

struct OptimizedSession;

type PreparedState = PreparedOperation<PreparedForward, PreparedTrain>;

fn work_limit(prepared: &PreparedState) -> usize {
    match prepared {
        PreparedState::Forward(prepared) => prepared.work_limit(),
        PreparedState::Train(prepared) => prepared.work_limit(),
    }
}

impl SessionEngine for OptimizedSession {
    type Failure = OperationFailure;
    type Prepared = PreparedState;

    fn control_failure(error: SessionError) -> Self::Failure {
        error.into()
    }

    fn accepts_verb(verb: &str) -> bool {
        matches!(verb, "forward" | "train")
    }

    fn handles(request: &EngineRequest) -> bool {
        resident_prediction::handles(request) || request.verb() == "train"
    }

    fn prepare(
        invocation: &RunnerInvocation,
        request: &EngineRequest,
        open: &Open,
    ) -> Result<(PreparedState, ProtocolJsonValue), OperationFailure> {
        prepare(invocation, request, open)
    }

    fn publish_success(
        ordinary: OrdinaryRequest<'_>,
        product: publication::Product,
    ) -> Result<u8, u8> {
        publication::success(
            ordinary.request,
            ordinary.request_sha256,
            ordinary.plan,
            product,
        )
    }

    fn publish_failure(ordinary: OrdinaryRequest<'_>, failure: OperationFailure) -> Result<u8, u8> {
        publication::failure(
            ordinary.request,
            ordinary.request_sha256,
            ordinary.plan,
            failure,
        )
    }
}

fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    open: &Open,
) -> Result<(PreparedState, ProtocolJsonValue), OperationFailure> {
    admission::admit_session(request)?;
    let source = authenticate_process_source(invocation, "rust_optimized")?;
    // Authenticate OPEN work before decoding parameters or tensors.
    kamerton_host_runner::request_roles::train_sequence::admit_open_work_limit(
        invocation.request_path(),
        request,
        open.work_limit,
    )?;
    let roles = request
        .inputs()
        .iter()
        .map(|artifact| artifact.name())
        .collect::<Vec<_>>();
    let inputs =
        kamerton_host_runner::request_roles::forward_request::authenticate_captured_inputs(
            invocation.request_path(),
            request,
            &roles,
        )?;
    let prepared = if request.verb() == "train" {
        PreparedState::Train(Box::new(PreparedTrain::new_session(request, &inputs)?))
    } else {
        PreparedState::Forward(Box::new(PreparedForward::new(
            request,
            &inputs,
            SessionWorkMode::PositivePrefix,
        )?))
    };
    if work_limit(&prepared) != open.work_limit {
        return Err(OperationFailure::usage("prepared work limit differs"));
    }
    Ok((prepared, source))
}
