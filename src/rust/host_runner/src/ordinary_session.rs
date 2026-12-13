//! Family session orchestration over engine-owned resident state and publication callbacks.

use crate::operation_error::OperationFailure;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_runner_support::{
    ArtifactPublicationPlan, OrdinaryRequest, ParsedRequestDocument, RunnerInvocation,
    SourceContext,
    ordinary_session::{
        Command, Open, ProcessChannels, Session, SessionError, SessionWorkMode,
        authenticate_source_binding, committed_report_reference, read_frame, write_frame,
    },
    parse_process_request,
};
use std::{
    ffi::OsString,
    io::{Read, Write},
};

/// An engine's resident numerical owner. No backend or tensor type enters the family driver.
pub trait PreparedSession: Sized {
    /// Engine-owned final output, handed to its ordinary publisher only at FINISH.
    type Product;
    /// The engine's ordinary failure, including its own capability-refusal evidence.
    type Failure;

    /// Executes the next positive prefix, returning the actual cumulative completed work.
    ///
    /// # Errors
    /// A failed prefix must poison the owner before returning; it cannot be retried.
    fn run(&mut self, count: usize) -> Result<u64, Self::Failure>;

    /// Consumes a complete live owner and captures its ordinary final output.
    ///
    /// # Errors
    /// Refuses incomplete, poisoned or otherwise invalid state without publication.
    fn finish(self) -> Result<Self::Product, Self::Failure>;
}

/// One engine's concrete forward or training owner, with no shared backend or admission policy.
pub enum PreparedOperation<Forward, Train> {
    /// The engine's retained prediction owner.
    Forward(Box<Forward>),
    /// The engine's retained optimizer owner.
    Train(Box<Train>),
}

impl<Forward, Train> PreparedSession for PreparedOperation<Forward, Train>
where
    Forward: PreparedSession,
    Train: PreparedSession<Product = Forward::Product, Failure = Forward::Failure>,
{
    type Product = Forward::Product;
    type Failure = Forward::Failure;

    fn run(&mut self, count: usize) -> Result<u64, Self::Failure> {
        match self {
            Self::Forward(prepared) => prepared.run(count),
            Self::Train(prepared) => prepared.run(count),
        }
    }

    fn finish(self) -> Result<Self::Product, Self::Failure> {
        match self {
            Self::Forward(prepared) => (*prepared).finish(),
            Self::Train(prepared) => (*prepared).finish(),
        }
    }
}

/// Engine callbacks retain admission, numerical work, capabilities and report semantics.
pub trait SessionEngine {
    /// Ordinary engine failure; the protocol driver must not discard its payload.
    type Failure;
    /// Concrete engine-owned resident state, never another engine's implementation.
    type Prepared: PreparedSession<Failure = Self::Failure>;

    /// Classifies a wire/control error without flattening a numerical or capability error.
    fn control_failure(error: SessionError) -> Self::Failure;

    /// Classifies a prepublication control error using already authenticated prepared metadata.
    /// No engine operation or state reread belongs here; the default preserves ordinary errors.
    fn prepared_control_failure(_prepared: &Self::Prepared, error: SessionError) -> Self::Failure {
        Self::control_failure(error)
    }

    /// Admits the CLI operation without reading a request or executing numerical work.
    fn accepts_verb(verb: &str) -> bool {
        matches!(verb, "forward" | "train")
    }

    /// Recognizes an embedded ordinary request supported by this engine's session owner.
    fn handles(request: &EngineRequest) -> bool;

    /// Authenticates admission, source, declared work and inputs before constructing the owner.
    ///
    /// # Errors
    /// Preserves the engine's ordinary failure classification before READY.
    fn prepare(
        invocation: &RunnerInvocation,
        request: &EngineRequest,
        open: &Open,
    ) -> Result<(Self::Prepared, ProtocolJsonValue), Self::Failure>;

    /// Commits the engine's ordinary outputs and report, report last.
    ///
    /// # Errors
    /// Returns the ordinary publication failure code; no FINISHED response is emitted.
    fn publish_success(
        ordinary: OrdinaryRequest<'_>,
        product: <Self::Prepared as PreparedSession>::Product,
    ) -> Result<u8, u8>;

    /// Publishes the engine's ordinary no-output failure report.
    ///
    /// # Errors
    /// Returns the ordinary failure code when the report cannot be committed.
    fn publish_failure(ordinary: OrdinaryRequest<'_>, failure: Self::Failure) -> Result<u8, u8>;
}

/// Returns whether `request` is a `train` or resident `forward` sequence eligible for a session.
#[must_use]
pub fn handles_forward_or_train(request: &EngineRequest) -> bool {
    request.verb() == "train"
        || (request.verb() == "forward"
            && crate::request_roles::forward_sequence::is_sequence(request))
}

/// Admits one session forward request and requires it to be a resident forward sequence.
///
/// # Errors
/// Returns usage [`OperationFailure`] if forward admission fails or is a single-input forward.
pub fn admit_session_forward_sequence(
    request: &EngineRequest,
) -> Result<kamerton_configuration::AdmittedConfiguration, OperationFailure> {
    match crate::request_roles::forward_request::admit(request).map_err(OperationFailure::usage)? {
        crate::request_roles::forward_request::ForwardAdmission::Sequence(configuration) => {
            Ok(configuration)
        }
        crate::request_roles::forward_request::ForwardAdmission::Single(_) => {
            Err(OperationFailure::usage("resident sequence required"))
        }
    }
}

/// Maps one ordinary publication exit code or process failure into a session exit result.
///
/// # Errors
/// Returns the classified `u8` exit code when publication fails or overflows `u8`.
pub fn process_exit_code(
    result: Result<i32, kamerton_runner_support::ProcessFailure>,
) -> Result<u8, u8> {
    result
        .map_err(kamerton_runner_support::ProcessFailure::exit_code)
        .and_then(|code| u8::try_from(code).map_err(|_| 4))
}

/// Borrowed session-open inputs shared by engine `prepare` callbacks.
pub struct SessionPrepareContext<'a> {
    /// Parsed CLI invocation carrying the request path and compiled source carrier.
    pub invocation: &'a RunnerInvocation,
    /// Embedded ordinary request decoded from the OPEN frame.
    pub request: &'a EngineRequest,
    /// Decoded OPEN frame carrying the admitted work limit.
    pub open: &'a Open,
    /// Registered engine identifier used to verify the compiled source carrier.
    pub engine_id: &'a str,
    /// Declared input role names to authenticate before constructing the resident owner.
    pub roles: &'a [&'a str],
}

/// Authenticates session source, open work limit, and captured inputs, then builds and bounds
/// the engine's resident session owner.
///
/// # Errors
/// Preserves the engine's ordinary failure classification for admission, authentication, or bounds.
pub fn prepare_session_state<Prepared, Failure>(
    context: SessionPrepareContext<'_>,
    map_host_failure: impl Fn(OperationFailure) -> Failure,
    build_prepared: impl FnOnce(
        &kamerton_runner_support::AuthenticatedInputs,
    ) -> Result<Prepared, Failure>,
    work_limit: impl Fn(&Prepared) -> usize,
    bound_failure: impl Fn(&Prepared, OperationFailure) -> Failure,
) -> Result<(Prepared, ProtocolJsonValue), Failure> {
    let source = authenticate_process_source(context.invocation, context.engine_id)
        .map_err(&map_host_failure)?;
    crate::request_roles::train_sequence::admit_open_work_limit(
        context.invocation.request_path(),
        context.request,
        context.open.work_limit,
    )
    .map_err(&map_host_failure)?;
    let inputs = crate::request_roles::forward_request::authenticate_captured_inputs(
        context.invocation.request_path(),
        context.request,
        context.roles,
    )
    .map_err(&map_host_failure)?;
    let prepared = build_prepared(&inputs)?;
    if work_limit(&prepared) != context.open.work_limit {
        return Err(bound_failure(
            &prepared,
            OperationFailure::usage("prepared work limit differs"),
        ));
    }
    Ok((prepared, source))
}

/// Authenticates the executable's compiled source carrier against its declared reference.
///
/// Call after engine admission. The environment supplies only a locator; the existing verifier
/// checks the complete seven-field compiled carrier, consumed versions and source read set.
/// No numerical or capability failure passes through this helper.
///
/// # Errors
/// Returns ordinary I/O failure for an absent compiled carrier, reference or failed custody.
pub fn authenticate_process_source(
    invocation: &RunnerInvocation,
    engine: &str,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let source = invocation
        .source_context()
        .ok_or_else(|| OperationFailure::io("compiled session source is unbound"))?;
    let reference = std::env::var("KAMERTON_SOURCE_BINDING_REFERENCE")
        .map_err(|_| OperationFailure::io("session source reference absent"))?;
    authenticate_source_binding(
        invocation.request_path(),
        reference.as_bytes(),
        source,
        engine,
    )
    .map_err(|_| OperationFailure::io("session source binding differs"))
}

#[cfg(test)]
#[test]
fn should_refuse_missing_compiled_source_when_the_process_has_no_authenticated_carrier()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a valid ordinary invocation with no compiled source context and no source-file reads.
    let invocation = RunnerInvocation::parse(
        [
            "forward",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ]
        .map(OsString::from),
        kamerton_runner_support::is_ordinary_verb,
    )
    .map_err(|_| "valid ordinary invocation required")?;
    // When: the process-source helper is called, without treating environment contents as authority.
    let failure = authenticate_process_source(&invocation, "rust_optimized")
        .err()
        .ok_or("unbound executable must be refused")?;
    // Then: missing compiled facts fail as ordinary I/O before any caller locator can substitute them.
    assert!(matches!(
        failure.class,
        crate::operation_error::OperationFailureClass::Io
    ));
    assert_eq!(failure.message, "compiled session source is unbound");
    Ok(())
}

/// Runs the family's framed process session without a clock or a numerical implementation.
#[must_use]
pub fn run<Engine: SessionEngine>(arguments: Vec<OsString>, source: Option<SourceContext>) -> u8 {
    let Some(invocation) = invocation::<Engine>(arguments, source) else {
        return 2;
    };
    let mut channels = match ProcessChannels::capture() {
        Ok(channels) => channels,
        Err(error) => return error.exit_code(),
    };
    serve::<Engine>(&invocation, &mut channels.input, &mut channels.output)
        .unwrap_or_else(|code| code)
}

#[cfg(any(test, feature = "test-support"))]
/// Serves one framed ordinary session over caller-supplied channels for test controls.
///
/// # Errors
/// Returns the ordinary session exit code when opening, command framing, or publication fails.
pub fn serve_channels<Engine: SessionEngine>(
    invocation: &RunnerInvocation,
    input: &mut impl Read,
    output: &mut impl Write,
) -> Result<u8, u8> {
    serve::<Engine>(invocation, input, output)
}

fn invocation<Engine: SessionEngine>(
    arguments: Vec<OsString>,
    source: Option<SourceContext>,
) -> Option<RunnerInvocation> {
    let [verb, flag, report_flag, report_path] = arguments.as_slice() else {
        return None;
    };
    if !verb.to_str().is_some_and(Engine::accepts_verb)
        || flag != "--session"
        || report_flag != "--report"
    {
        return None;
    }
    // This lexical anchor supplies only request-relative artifact resolution. No file is read.
    let anchor = std::env::current_dir().ok()?.join("request.json");
    RunnerInvocation::parse(
        [
            verb.clone(),
            "--request".into(),
            anchor.into_os_string(),
            report_flag.clone(),
            report_path.clone(),
        ],
        Engine::accepts_verb,
    )
    .ok()
    .map(|invocation| invocation.with_source_context(source))
}

fn serve<Engine: SessionEngine>(
    invocation: &RunnerInvocation,
    input: &mut impl Read,
    output: &mut impl Write,
) -> Result<u8, u8> {
    let OpenedSession {
        open,
        document,
        plan,
        work_mode,
    } = opening::<Engine>(invocation, input)?;
    let ordinary = OrdinaryRequest {
        invocation,
        request: &document.request,
        request_sha256: &document.canonical_sha256,
        plan: &plan,
    };
    let (mut prepared, source) = match Engine::prepare(invocation, ordinary.request, &open) {
        Ok(prepared) => prepared,
        Err(failure) => return Engine::publish_failure(ordinary, failure),
    };
    let mut session = Session::with_work_mode(&open, work_mode);
    respond::<Engine>(
        output,
        &session.ready(ordinary.request_sha256, source),
        ordinary,
        &prepared,
    )?;
    loop {
        let command = read_frame(input)
            .and_then(|bytes| Command::parse_with_mode(&bytes, session.work_mode()))
            .and_then(|command| {
                session.accept(&command)?;
                Ok(command)
            })
            .map_err(|error| control_failure::<Engine>(ordinary, &prepared, error))?;
        let response = match command {
            Command::Empty { .. } => session.empty(),
            Command::Run { count, .. } => {
                let completed = match prepared.run(count) {
                    Ok(completed) => completed,
                    Err(failure) => return Engine::publish_failure(ordinary, failure),
                };
                session
                    .completed(completed)
                    .map_err(|error| control_failure::<Engine>(ordinary, &prepared, error))?
            }
            Command::Finish { .. } => {
                let report = finish::<Engine>(prepared, ordinary, input)?;
                // Already committed: a failed terminal response must never replace the report.
                write_frame(output, &session.finished(report)).map_err(SessionError::exit_code)?;
                return Ok(0);
            }
        };
        respond::<Engine>(output, &response, ordinary, &prepared)?;
    }
}

struct OpenedSession {
    open: Open,
    document: ParsedRequestDocument,
    plan: ArtifactPublicationPlan,
    work_mode: SessionWorkMode,
}

/// Resolve the unchanged ordinary publication plan before invoking any engine callback.
fn opening<Engine: SessionEngine>(
    invocation: &RunnerInvocation,
    input: &mut impl Read,
) -> Result<OpenedSession, u8> {
    let open = Open::parse_with_mode(
        &read_frame(input).map_err(SessionError::exit_code)?,
        opening_parse_mode(invocation),
    )
    .map_err(SessionError::exit_code)?;
    let document = parse_process_request(&open.request_bytes).map_err(|error| error.exit_code())?;
    let request = &document.request;
    if invocation.verb() != request.verb() || !Engine::handles(request) {
        return Err(2);
    }
    let work_mode = session_work_mode(invocation, request);
    if open.work_limit > work_mode.maximum() {
        return Err(SessionError::Usage.exit_code());
    }
    let plan = ArtifactPublicationPlan::resolve(
        invocation.request_path(),
        invocation.report_path(),
        document.canonical_sha256.as_str(),
        request,
    )
    .map_err(|error| if error.invalid_request() { 2 } else { 4 })?;
    Ok(OpenedSession {
        open,
        document,
        plan,
        work_mode,
    })
}

fn respond<Engine: SessionEngine>(
    output: &mut impl Write,
    response: &ProtocolJsonValue,
    ordinary: OrdinaryRequest<'_>,
    prepared: &Engine::Prepared,
) -> Result<(), u8> {
    write_frame(output, response)
        .map_err(|error| control_failure::<Engine>(ordinary, prepared, error))
}

fn opening_parse_mode(invocation: &RunnerInvocation) -> SessionWorkMode {
    match invocation.verb() {
        "forward" | "train" => SessionWorkMode::PositivePrefix,
        _ => SessionWorkMode::Exact,
    }
}

fn session_work_mode(invocation: &RunnerInvocation, request: &EngineRequest) -> SessionWorkMode {
    if invocation.verb() == "forward"
        || (invocation.verb() == "train"
            && crate::request_roles::train_sequence::is_cyclic(request))
    {
        SessionWorkMode::PositivePrefix
    } else {
        SessionWorkMode::Exact
    }
}

fn control_failure<Engine: SessionEngine>(
    ordinary: OrdinaryRequest<'_>,
    prepared: &Engine::Prepared,
    error: SessionError,
) -> u8 {
    let failure = Engine::prepared_control_failure(prepared, error);
    Engine::publish_failure(ordinary, failure).unwrap_or_else(|code| code)
}

/// Check EOF before capturing output; after commit, only return the committed report reference.
fn finish<Engine: SessionEngine>(
    prepared: Engine::Prepared,
    ordinary: OrdinaryRequest<'_>,
    input: &mut impl Read,
) -> Result<ProtocolJsonValue, u8> {
    let mut trailing = [0];
    input
        .read(&mut trailing)
        .map_err(|_| SessionError::Io)
        .and_then(|count| {
            if count == 0 {
                Ok(())
            } else {
                Err(SessionError::Usage)
            }
        })
        .map_err(|error| control_failure::<Engine>(ordinary, &prepared, error))?;
    let product = match prepared.finish() {
        Ok(product) => product,
        Err(failure) => return Err(Engine::publish_failure(ordinary, failure)?),
    };
    Engine::publish_success(ordinary, product)?;
    committed_report_reference(
        ordinary.invocation.request_path(),
        ordinary.invocation.report_path(),
    )
    .map_err(SessionError::exit_code)
}

#[cfg(any(test, feature = "test-support"))]
pub mod delayed_completion;

#[cfg(test)]
mod when_delayed_completion_controls_fail_tests;
#[cfg(test)]
mod when_ordinary_session_controls_are_routed_tests;
