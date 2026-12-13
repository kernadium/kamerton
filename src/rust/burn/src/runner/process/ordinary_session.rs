//! Burn-owned admission, runtime state and outcomes behind the shared Rust session driver.

use super::{admission, execution, forward, outcome, parameter_authority::Failure};
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_host_runner::ordinary_session::{
    PreparedSession, SessionEngine, authenticate_process_source,
};
use kamerton_runner_support::{
    OrdinaryRequest, RunnerInvocation, SourceContext,
    ordinary_session::{Open, SessionError, SessionWorkMode},
};
use std::ffi::OsString;

pub(super) fn run(arguments: Vec<OsString>, source: Option<SourceContext>) -> u8 {
    kamerton_host_runner::ordinary_session::run::<BurnSession>(arguments, source)
}

struct BurnSession;

struct SessionFailure {
    error: Failure,
    source: Option<String>,
}

impl From<Failure> for SessionFailure {
    fn from(error: Failure) -> Self {
        Self {
            error,
            source: None,
        }
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
enum PreparedState {
    Forward(Box<super::forward_sequence::PreparedForward>),
    Train(Box<super::train::PreparedTrain>),
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
impl PreparedState {
    fn work_limit(&self) -> usize {
        match self {
            Self::Forward(prepared) => prepared.work_limit(),
            Self::Train(prepared) => prepared.work_limit(),
        }
    }

    fn failure(&self, error: Failure) -> SessionFailure {
        SessionFailure {
            error,
            source: match self {
                Self::Forward(_) => None,
                Self::Train(prepared) => Some(prepared.source_configuration().to_owned()),
            },
        }
    }

    #[cfg(test)]
    fn set_completion_primitive(
        &mut self,
        primitive: std::sync::Arc<dyn crate::engine::completion::BurnCompletionPrimitive>,
    ) {
        match self {
            Self::Forward(prepared) => prepared.set_completion_primitive(primitive),
            Self::Train(prepared) => prepared.set_completion_primitive(primitive),
        }
    }
}

impl SessionEngine for BurnSession {
    type Failure = SessionFailure;
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    type Prepared = PreparedState;
    #[cfg(not(any(feature = "cpu", feature = "rocm")))]
    type Prepared = UnconfiguredForward;

    fn control_failure(error: SessionError) -> SessionFailure {
        let message = match error {
            SessionError::Usage => "ordinary session control or work bound differs",
            SessionError::Io => "ordinary session frame transport failed",
        };
        (error.exit_code(), message.into()).into()
    }

    fn prepared_control_failure(prepared: &Self::Prepared, error: SessionError) -> SessionFailure {
        let failure = Self::control_failure(error);
        #[cfg(any(feature = "cpu", feature = "rocm"))]
        {
            prepared.failure(failure.error)
        }
        #[cfg(not(any(feature = "cpu", feature = "rocm")))]
        {
            let _ = prepared;
            failure
        }
    }

    fn accepts_verb(verb: &str) -> bool {
        matches!(verb, "forward" | "train")
    }

    fn handles(request: &EngineRequest) -> bool {
        admission::envelope(request)
            && (request.verb() == "train"
                || (request.verb() == "forward"
                    && kamerton_host_runner::request_roles::forward_sequence::is_sequence(request)))
    }

    fn prepare(
        invocation: &RunnerInvocation,
        request: &EngineRequest,
        open: &Open,
    ) -> Result<(Self::Prepared, ProtocolJsonValue), SessionFailure> {
        let configuration = admit(request)?;
        #[cfg(feature = "cpu")]
        super::cpu_workers::start_for_route(request.requested_execution());
        // Before the ROCm device starts; an unusable named store is a configuration error there.
        #[cfg(feature = "rocm")]
        super::tuning_root::keep_route_tuning_choices_in_declared_root(
            request.requested_execution(),
        )
        .map_err(|refusal| (2_u8, refusal.to_string()))?;
        let source = authenticate_process_source(invocation, "rust_burn")
            .map_err(|failure| (4_u8, failure.message))?;
        prepare_authenticated(
            invocation.request_path(),
            request,
            open.work_limit,
            configuration,
            source,
        )
    }

    fn publish_success(
        ordinary: OrdinaryRequest<'_>,
        product: <Self::Prepared as PreparedSession>::Product,
    ) -> Result<u8, u8> {
        #[cfg(any(feature = "cpu", feature = "rocm"))]
        {
            let (members, provenance) = product;
            outcome::success_with_provenance(
                ordinary.request,
                ordinary.request_sha256,
                ordinary.plan,
                members,
                provenance,
            )
        }
        #[cfg(not(any(feature = "cpu", feature = "rocm")))]
        {
            let _ = product;
            outcome::unavailable_runtime(ordinary.request, ordinary.request_sha256, ordinary.plan)
        }
    }

    fn publish_failure(ordinary: OrdinaryRequest<'_>, failure: SessionFailure) -> Result<u8, u8> {
        let (code, message) = failure.error;
        if admit(ordinary.request).is_err() {
            return outcome::failure(
                ordinary.request,
                ordinary.request_sha256,
                ordinary.plan,
                true,
                &message,
            );
        }
        outcome::state_failure(
            ordinary.request,
            ordinary.request_sha256,
            ordinary.plan,
            code,
            &message,
            failure.source.as_deref(),
        )
    }
}

fn prepare_authenticated(
    request_path: &std::path::Path,
    request: &EngineRequest,
    work_limit: usize,
    configuration: kamerton_configuration::AdmittedConfiguration,
    source: ProtocolJsonValue,
) -> Result<(<BurnSession as SessionEngine>::Prepared, ProtocolJsonValue), SessionFailure> {
    kamerton_host_runner::request_roles::train_sequence::admit_open_work_limit(
        request_path,
        request,
        work_limit,
    )
    .map_err(outcome::operation_failure)?;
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
        .map_err(|failure| (4_u8, failure.message))?;
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    {
        let mut source_configuration = None;
        let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prepare_state(request, &inputs, configuration, &mut source_configuration)
        }))
        .unwrap_or_else(|_| Err((1, panic_message(request).into())))
        .map_err(|error| SessionFailure {
            error,
            source: source_configuration,
        })?;
        if prepared.work_limit() != work_limit {
            return Err(prepared.failure((2, "prepared work limit differs".into())));
        }
        Ok((prepared, source))
    }
    #[cfg(not(any(feature = "cpu", feature = "rocm")))]
    {
        let _ = (configuration, inputs, source);
        Err((1, "this executable has no ROCm implementation".into()).into())
    }
}

fn admit(
    request: &EngineRequest,
) -> Result<kamerton_configuration::AdmittedConfiguration, Failure> {
    if request.requests_fp16() {
        return Err((
            2,
            kamerton_contracts::v1::FP16_NOT_IN_TRAINING_RECIPE.into(),
        ));
    }
    if request.allow_substitution()
        || !admission::declarations(request)
        || !kamerton_runner_support::is_ordinary_verb(request.verb())
        || !execution::offered(request.requested_execution())
    {
        return Err((
            2,
            "request does not select an offered rust_burn route".into(),
        ));
    }
    if request.verb() == "train" {
        super::train::admit_session(request)
            .map(|admission| admission.configuration)
            .map_err(|reason| (2, reason))
    } else {
        forward::admit(request).map_err(|reason| (2, reason.into()))
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn panic_message(request: &EngineRequest) -> &'static str {
    if request.verb() == "train" {
        "Burn ROCm train sequence panicked"
    } else {
        "Burn ROCm forward panicked"
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn prepare_state(
    request: &EngineRequest,
    inputs: &kamerton_runner_support::AuthenticatedInputs,
    configuration: kamerton_configuration::AdmittedConfiguration,
    source: &mut Option<String>,
) -> Result<PreparedState, Failure> {
    if request.verb() == "train" {
        let admission = super::train::admit_session(request).map_err(|reason| (2, reason))?;
        let work = kamerton_host_runner::request_roles::train_sequence::TrainWork::for_session(
            request,
            inputs,
            admission.steps.len(),
        )
        .map_err(outcome::operation_failure)?;
        Ok(PreparedState::Train(Box::new(
            super::train::PreparedTrain::new_session(
                request,
                inputs,
                configuration,
                &admission.steps,
                work,
                source,
            )?,
        )))
    } else {
        let generation = super::parameter_authority::adopt(request, inputs)?;
        Ok(PreparedState::Forward(Box::new(
            super::forward_sequence::PreparedForward::new(
                request,
                inputs,
                &configuration,
                generation,
                SessionWorkMode::PositivePrefix,
            )?,
        )))
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
impl PreparedSession for PreparedState {
    type Product = super::PublishedPhase;
    type Failure = SessionFailure;

    fn run(&mut self, count: usize) -> Result<u64, SessionFailure> {
        match self {
            Self::Forward(prepared) => prepared.run(count).map_err(SessionFailure::from),
            Self::Train(prepared) => prepared.run(count).map_err(|error| SessionFailure {
                error,
                source: Some(prepared.source_configuration().to_owned()),
            }),
        }
    }

    fn finish(self) -> Result<Self::Product, SessionFailure> {
        match self {
            Self::Forward(prepared) => (*prepared).finish().map_err(SessionFailure::from),
            Self::Train(prepared) => {
                let source = Some(prepared.source_configuration().to_owned());
                (*prepared)
                    .finish()
                    .map_err(|error| SessionFailure { error, source })
            }
        }
    }
}

#[cfg(not(any(feature = "cpu", feature = "rocm")))]
struct UnconfiguredForward;

#[cfg(not(any(feature = "cpu", feature = "rocm")))]
impl PreparedSession for UnconfiguredForward {
    type Product = (Vec<(&'static str, Vec<u8>)>, ProtocolJsonValue);
    type Failure = SessionFailure;

    fn run(&mut self, _count: usize) -> Result<u64, SessionFailure> {
        Err((1, "this executable has no ROCm implementation".into()).into())
    }

    fn finish(self) -> Result<Self::Product, SessionFailure> {
        Err((1, "this executable has no ROCm implementation".into()).into())
    }
}

#[cfg(all(test, feature = "cpu"))]
mod when_completion_is_delayed_tests;
