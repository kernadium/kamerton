//! The shared ordinary process entry, from the shell-free invocation to the engine's selected route.
//!
//! Each engine passes its routes in one explicit call from its own entry point. The shared entry
//! applies the protocol steps that are the same for every engine; route selection, the input roles
//! a route consumes, execution, refusal reports and every result stay with the engine.

use std::ffi::OsString;

use kamerton_contracts::v1::EngineRequest;

use crate::{
    ArtifactAuthenticationError, ArtifactPublicationPlan, AuthenticatedInputs, InputCapturePolicy,
    OrdinaryRouteRules, OrdinarySelection, ProcessFailure, RunnerInvocation, SourceContext,
    authenticate_inputs_with_policy, is_ordinary_verb, request_process_exit, select_ordinary_route,
};

/// Selects the framed or ordinary entry without changing either engine-owned admission path.
#[must_use]
pub fn run_process_or_session(
    arguments: impl IntoIterator<Item = OsString>,
    source: Option<SourceContext>,
    session: impl FnOnce(Vec<OsString>, Option<SourceContext>) -> u8,
    ordinary: impl FnOnce(Vec<OsString>, Option<SourceContext>) -> u8,
) -> u8 {
    let arguments = arguments.into_iter().collect::<Vec<_>>();
    if arguments
        .get(1)
        .is_some_and(|argument| argument == "--session")
    {
        session(arguments, source)
    } else {
        ordinary(arguments, source)
    }
}

/// Dispatches `--session` directly or parses an ordinary single-request invocation first.
#[must_use]
pub fn run_session_or_ordinary_invocation(
    arguments: impl IntoIterator<Item = OsString>,
    source: Option<SourceContext>,
    session: impl FnOnce(Vec<OsString>, Option<SourceContext>) -> u8,
    ordinary: impl FnOnce(&RunnerInvocation) -> Result<u8, u8>,
) -> u8 {
    run_process_or_session(arguments, source, session, |arguments, source| {
        let Ok(invocation) = RunnerInvocation::parse(arguments, is_ordinary_verb) else {
            return 2;
        };
        ordinary(&invocation.with_source_context(source)).unwrap_or_else(|code| code)
    })
}

/// One engine's ordinary routes: the engine-owned functions the shared entry calls, in order.
#[derive(Clone, Copy)]
pub struct OrdinaryRoutes<ResolvedExecution, Refusal, EnvelopeRefusal> {
    /// The engine's envelope rules; any refusal is a usage failure, before a report can be bound.
    pub validate_envelope: fn(&EngineRequest) -> Result<(), EnvelopeRefusal>,
    /// The engine's semantic admission rules for route selection.
    pub route_rules: OrdinaryRouteRules<ResolvedExecution, Refusal>,
    /// The declared input roles whose authenticated bytes the selected route consumes.
    pub consumed_roles: fn(&EngineRequest, OrdinarySelection<ResolvedExecution>) -> Vec<&str>,
    /// Supplies bounded capture only after engine route admission and the preflight control.
    pub input_capture_policy:
        fn(&EngineRequest) -> Result<InputCapturePolicy, ArtifactAuthenticationError>,
    /// Checks the selected route's work-control input, such as a forward sequence's control,
    /// before any other declared input is read. `None` continues to input authentication;
    /// `Some` ends the process with the outcome the engine published for its refusal.
    pub preflight: fn(
        OrdinaryRequest<'_>,
        OrdinarySelection<ResolvedExecution>,
    ) -> Option<Result<i32, ProcessFailure>>,
    /// Runs the selected route on its authenticated inputs and publishes its outcome.
    pub execute: fn(
        OrdinaryRequest<'_>,
        OrdinarySelection<ResolvedExecution>,
        &AuthenticatedInputs,
    ) -> Result<i32, ProcessFailure>,
    /// Publishes the report of a request the engine refused to select a route for.
    pub refuse: fn(OrdinaryRequest<'_>, Refusal) -> Result<i32, ProcessFailure>,
}

/// One decoded ordinary request bound to its invocation and create-once publication plan.
#[derive(Clone, Copy)]
pub struct OrdinaryRequest<'process> {
    /// The shell-free invocation with the executable's compiled source context.
    pub invocation: &'process RunnerInvocation,
    /// The decoded request; its verb is the invocation's and the engine admitted its envelope.
    pub request: &'process EngineRequest,
    /// Digest of the request's canonical bytes.
    pub request_sha256: &'process str,
    /// Where the request's artifacts and report are published.
    pub plan: &'process ArtifactPublicationPlan,
}

/// Runs one ordinary process through the engine's routes and returns its exit code.
///
/// Parses the invocation with the ordinary verb table, attaches the source context and reads the
/// bounded request. A request whose verb differs from the invocation's, whose envelope the engine
/// refuses, or whose declared publication paths are invalid is a usage failure; a plan that cannot
/// be resolved for any other reason is an I/O-or-format failure. Then the route is selected under
/// the engine's rules, or the engine publishes its refusal. The engine's preflight then checks
/// the selected route's work control; a selected route's consumed inputs are authenticated (any
/// failure is an I/O-or-format failure) before the engine executes it.
#[must_use]
pub fn ordinary_process_exit<ResolvedExecution: Copy, Refusal, EnvelopeRefusal>(
    arguments: impl IntoIterator<Item = OsString>,
    source: Option<SourceContext>,
    routes: OrdinaryRoutes<ResolvedExecution, Refusal, EnvelopeRefusal>,
) -> u8 {
    request_process_exit(
        RunnerInvocation::parse(arguments, is_ordinary_verb)
            .map(|invocation| invocation.with_source_context(source)),
        RunnerInvocation::request_path,
        |invocation, document| {
            let request = &document.request;
            if invocation.verb() != request.verb() {
                return Err(ProcessFailure::Usage);
            }
            (routes.validate_envelope)(request).map_err(|_| ProcessFailure::Usage)?;
            let plan = ArtifactPublicationPlan::resolve(
                invocation.request_path(),
                invocation.report_path(),
                document.canonical_sha256.as_str(),
                request,
            )
            .map_err(|error| {
                if error.invalid_request() {
                    ProcessFailure::Usage
                } else {
                    ProcessFailure::IoOrFormat
                }
            })?;
            let ordinary = OrdinaryRequest {
                invocation,
                request,
                request_sha256: &document.canonical_sha256,
                plan: &plan,
            };
            match select_ordinary_route(request, routes.route_rules) {
                Ok(selection) => {
                    if let Some(refused) = (routes.preflight)(ordinary, selection) {
                        return refused;
                    }
                    let policy = (routes.input_capture_policy)(request)
                        .map_err(|_| ProcessFailure::IoOrFormat)?;
                    let authenticated = authenticate_inputs_with_policy(
                        invocation.request_path(),
                        request,
                        &(routes.consumed_roles)(request, selection),
                        &policy,
                    )
                    .map_err(|_| ProcessFailure::IoOrFormat)?;
                    (routes.execute)(ordinary, selection, &authenticated)
                }
                Err(refusal) => (routes.refuse)(ordinary, refusal),
            }
        },
    )
}
