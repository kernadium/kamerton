//! Educational admission, retained native owners and ordinary publication behind the family driver.

use super::{
    artifact_authentication::AuthenticatedInputs,
    forward::forward_sequence::PreparedForward,
    operation_error::OperationFailure,
    publication::verb_publication,
    training::{resident_sequence::PreparedTrain, train_application, train_sequence::TrainResult},
};
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_host_runner::ordinary_session::{
    PreparedSession, SessionEngine, SessionPrepareContext, admit_session_forward_sequence,
    handles_forward_or_train, prepare_session_state, process_exit_code as exit,
};
use kamerton_runner_support::{
    OrdinaryRequest, ProcessFailure, RunnerInvocation, SourceContext,
    ordinary_session::{Open, SessionError, SessionWorkMode},
};
use std::ffi::OsString;

pub(super) fn run(arguments: Vec<OsString>, source: Option<SourceContext>) -> u8 {
    kamerton_host_runner::ordinary_session::run::<EducationalSession>(arguments, source)
}

struct EducationalSession;

struct SessionFailure {
    operation: OperationFailure,
    admitted_source_configuration: Option<String>,
}

impl From<OperationFailure> for SessionFailure {
    fn from(operation: OperationFailure) -> Self {
        Self {
            operation,
            admitted_source_configuration: None,
        }
    }
}

enum PreparedState {
    Forward(Box<PreparedForward>),
    Train(Box<PreparedTrain>),
}

enum PreparedProduct {
    Forward(verb_publication::PublishedMembers),
    Train(Box<TrainResult>),
}

impl PreparedState {
    fn work_limit(&self) -> usize {
        match self {
            Self::Forward(prepared) => prepared.work_limit(),
            Self::Train(prepared) => prepared.work_limit(),
        }
    }

    fn failure(&self, operation: OperationFailure) -> SessionFailure {
        SessionFailure {
            operation,
            admitted_source_configuration: match self {
                Self::Forward(_) => None,
                Self::Train(prepared) => Some(prepared.source_configuration().to_owned()),
            },
        }
    }
}

impl SessionEngine for EducationalSession {
    type Failure = SessionFailure;
    type Prepared = PreparedState;

    fn control_failure(error: SessionError) -> Self::Failure {
        OperationFailure::from(error).into()
    }

    fn prepared_control_failure(prepared: &PreparedState, error: SessionError) -> Self::Failure {
        prepared.failure(error.into())
    }

    fn handles(request: &EngineRequest) -> bool {
        handles_forward_or_train(request)
            && super::request_semantics::validate_envelope(request).is_ok()
    }

    fn prepare(
        invocation: &RunnerInvocation,
        request: &EngineRequest,
        open: &Open,
    ) -> Result<(PreparedState, ProtocolJsonValue), SessionFailure> {
        let selection = super::protocol::dispatch::dispatch_session(request, |selection| selection)
            .map_err(OperationFailure::usage)?;
        let roles = super::application::captured_roles(request, selection);
        prepare_session_state(
            SessionPrepareContext {
                invocation,
                request,
                open,
                engine_id: "rust_educational",
                roles: &roles,
            },
            SessionFailure::from,
            |inputs| {
                if request.verb() == "train" {
                    prepare_train(request, inputs)
                } else {
                    prepare_forward(request, inputs, selection.resolved_execution())
                }
            },
            PreparedState::work_limit,
            PreparedState::failure,
        )
    }

    fn publish_success(ordinary: OrdinaryRequest<'_>, product: PreparedProduct) -> Result<u8, u8> {
        match product {
            PreparedProduct::Forward(members) => {
                committed_success(verb_publication::publish_success(
                    ordinary.request,
                    ordinary.request_sha256,
                    ordinary.plan,
                    members,
                    verb_publication::empty_provenance(),
                ))
            }
            PreparedProduct::Train(result) => {
                let source = result.source_configuration_sha256.clone();
                let outcome = train_application::complete_result(ordinary.request, *result).map(
                    |(result, provenance)| (result.final_step.into_final_members(), provenance),
                );
                committed_success(verb_publication::publish_state_outcome(
                    ordinary.request,
                    ordinary.request_sha256,
                    ordinary.plan,
                    Some(&source),
                    outcome,
                ))
            }
        }
    }

    fn publish_failure(ordinary: OrdinaryRequest<'_>, failure: SessionFailure) -> Result<u8, u8> {
        if let Err(error) =
            super::protocol::dispatch::dispatch_session(ordinary.request, |selection| selection)
        {
            return exit(super::application::publish_usage_report(ordinary, error));
        }
        if ordinary.request.verb() == "train" {
            exit(verb_publication::publish_state_outcome(
                ordinary.request,
                ordinary.request_sha256,
                ordinary.plan,
                failure.admitted_source_configuration.as_deref(),
                Err(failure.operation),
            ))
        } else {
            exit(verb_publication::publish_failure(
                ordinary.request,
                ordinary.request_sha256,
                ordinary.plan,
                failure.operation,
            ))
        }
    }
}

impl PreparedSession for PreparedState {
    type Product = PreparedProduct;
    type Failure = SessionFailure;

    fn run(&mut self, count: usize) -> Result<u64, SessionFailure> {
        match self {
            Self::Forward(prepared) => prepared.run(count).map_err(SessionFailure::from),
            Self::Train(prepared) => prepared.run(count).map_err(|operation| SessionFailure {
                operation,
                admitted_source_configuration: Some(prepared.source_configuration().to_owned()),
            }),
        }
    }

    fn finish(self) -> Result<PreparedProduct, SessionFailure> {
        match self {
            Self::Forward(prepared) => (*prepared)
                .finish()
                .map(PreparedProduct::Forward)
                .map_err(SessionFailure::from),
            Self::Train(prepared) => {
                let source = prepared.source_configuration().to_owned();
                (*prepared)
                    .finish()
                    .map(|result| PreparedProduct::Train(Box::new(result)))
                    .map_err(|operation| SessionFailure {
                        operation,
                        admitted_source_configuration: Some(source),
                    })
            }
        }
    }
}

fn prepare_forward(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    profile: crate::kernels::EducationalExecutionProfile,
) -> Result<PreparedState, SessionFailure> {
    let configuration = admit_session_forward_sequence(request)?;
    Ok(PreparedState::Forward(Box::new(PreparedForward::new(
        request,
        inputs,
        &configuration,
        profile,
        SessionWorkMode::PositivePrefix,
    )?)))
}

fn prepare_train(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<PreparedState, SessionFailure> {
    let mut admitted_source_configuration = None;
    let prepared = PreparedTrain::new_session(request, inputs, &mut admitted_source_configuration)
        .map_err(|operation| SessionFailure {
            operation,
            admitted_source_configuration,
        })?;
    Ok(PreparedState::Train(Box::new(prepared)))
}

fn committed_success(result: Result<i32, ProcessFailure>) -> Result<u8, u8> {
    exit(result).and_then(|code| if code == 0 { Ok(code) } else { Err(code) })
}
