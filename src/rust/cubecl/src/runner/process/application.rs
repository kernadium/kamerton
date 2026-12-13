//! Process adapter over the rust_cubecl CubeCL runner core.

use std::ffi::OsString;

use kamerton_contracts::v1::EngineRequest;

use super::{
    DispatchRoute, DispatchSelection, RequestDispatchError, apply_application,
    backward_application, backward_from_cache_application, capability_application, dispatch,
    execution_resolution, forward_application, initialization_application,
    operation_failure::OperationFailure,
    request_semantics, reset_application, train_application, train_request, train_step_application,
    verb_publication::{self, StateVerb, VerbContext},
};
use kamerton_runner_support::{
    AuthenticatedInputs, OrdinaryRequest, OrdinaryRoutes, ProcessFailure,
};

/// Runs one exact shell-free rust_cubecl process invocation.
///
/// The returned value is the frozen protocol exit classification. No human-readable output is
/// written to stdout; success or reached-operation failure is committed through the report path.
///
/// `source` is the executable's build-owned source projection; tests without one pass `None`.
#[must_use]
pub fn run_process_with_source(
    arguments: impl IntoIterator<Item = OsString>,
    source: Option<kamerton_runner_support::SourceContext>,
) -> u8 {
    // Before any CubeCL runtime starts; an unusable named store is a configuration error.
    if let Err(refusal) = super::tuning_root::keep_tuning_choices_in_declared_root() {
        eprintln!("rust_cubecl: {refusal}");
        return ProcessFailure::Usage.exit_code();
    }
    kamerton_runner_support::run_process_or_session(
        arguments,
        source,
        super::ordinary_session::run,
        |arguments, source| {
            kamerton_runner_support::ordinary_process_exit(
                arguments,
                source,
                OrdinaryRoutes {
                    validate_envelope: request_semantics::validate_envelope,
                    route_rules: dispatch::ROUTE_RULES,
                    consumed_roles: captured_roles,
                    input_capture_policy:
                        kamerton_host_runner::request_roles::forward_request::capture_policy,
                    preflight: check_forward_control,
                    execute: execute_selection,
                    refuse: publish_usage_report,
                },
            )
        },
    )
}

/// Admits a forward's declared roles, then authenticates and checks a forward sequence's control,
/// before any model or input file is read.
fn check_forward_control(
    ordinary: OrdinaryRequest<'_>,
    selection: DispatchSelection,
) -> Option<Result<i32, ProcessFailure>> {
    let refusal = forward_preflight(ordinary, selection.route()).err()?;
    Some(verb_publication::publish_failure(
        ordinary.request,
        ordinary.request_sha256,
        ordinary.plan,
        selection.route(),
        refusal,
    ))
}

/// Only a forward has roles to admit here; every route passes its control check, which reads
/// nothing unless the request is a forward sequence.
fn forward_preflight(
    ordinary: OrdinaryRequest<'_>,
    route: DispatchRoute,
) -> Result<(), OperationFailure> {
    if route == DispatchRoute::Forward {
        super::forward_request::preflight(ordinary.request)?;
    }
    super::forward_sequence::preflight(ordinary.invocation, ordinary.request)
}

// source-exception: rules=SOURCE_COMPLEXITY; reason=One exhaustive match routes each of the twelve protocol verbs at complexity 13, so a new verb cannot compile unrouted and no unreachable arm is needed; owner=Rust family
fn execute_selection(
    ordinary: OrdinaryRequest<'_>,
    selection: DispatchSelection,
    authenticated: &AuthenticatedInputs,
) -> Result<i32, ProcessFailure> {
    let OrdinaryRequest {
        invocation,
        request,
        request_sha256,
        plan,
    } = ordinary;
    let verb = VerbContext {
        request,
        request_sha256,
        plan,
        authenticated,
        runtime_route: selection.resolved_execution(),
        source: invocation.source_context(),
    };
    match selection.route() {
        DispatchRoute::Capabilities => capability_application::execute(
            invocation,
            request,
            request_sha256,
            plan,
            selection.resolved_execution(),
        ),
        DispatchRoute::Selftest => super::selftest_application::execute(
            request,
            request_sha256,
            plan,
            selection.resolved_execution(),
        ),
        DispatchRoute::Initialize => initialization_application::execute(
            request,
            request_sha256,
            plan,
            authenticated,
            selection.resolved_execution(),
        ),
        DispatchRoute::ResetNeurons => execute_state_route(verb, StateRoute::ResetNeurons),
        DispatchRoute::Inspect => execute_inspect(verb),
        DispatchRoute::Forward => execute_graph_route(verb, GraphRoute::Forward),
        DispatchRoute::Backward => execute_graph_route(verb, GraphRoute::Backward),
        DispatchRoute::BackwardFromCache => {
            execute_graph_route(verb, GraphRoute::BackwardFromCache)
        }
        DispatchRoute::DumpActivations => execute_graph_route(verb, GraphRoute::DumpActivations),
        DispatchRoute::ApplyOptimizer => execute_state_route(verb, StateRoute::ApplyOptimizer),
        DispatchRoute::Train => execute_state_route(verb, StateRoute::Train),
        DispatchRoute::TrainStep => execute_state_route(verb, StateRoute::TrainStep),
    }
}

/// The graph verbs, which consume no source state.
#[derive(Clone, Copy)]
enum GraphRoute {
    Forward,
    Backward,
    BackwardFromCache,
    DumpActivations,
}

/// The verbs that consume authenticated source state; their refusals report it.
#[derive(Clone, Copy)]
enum StateRoute {
    ApplyOptimizer,
    Train,
    TrainStep,
    ResetNeurons,
}

/// Prepares one graph verb, then publishes its outcome.
fn execute_graph_route(verb: VerbContext<'_>, route: GraphRoute) -> Result<i32, ProcessFailure> {
    let VerbContext {
        request,
        request_sha256,
        plan,
        authenticated,
        runtime_route,
        source,
    } = verb;
    let (dispatch_route, outcome) = match route {
        GraphRoute::Forward => (
            DispatchRoute::Forward,
            forward_application::prepare(request, authenticated, runtime_route, source),
        ),
        GraphRoute::Backward => (
            DispatchRoute::Backward,
            backward_application::prepare(request, authenticated, runtime_route, source),
        ),
        GraphRoute::BackwardFromCache => (
            DispatchRoute::BackwardFromCache,
            backward_from_cache_application::prepare(request, authenticated, runtime_route, source),
        ),
        GraphRoute::DumpActivations => (
            DispatchRoute::DumpActivations,
            super::dump_activations_application::prepare(
                request,
                authenticated,
                runtime_route,
                source,
            ),
        ),
    };
    verb_publication::publish_outcome(request, request_sha256, plan, dispatch_route, outcome)
}

/// Prepares one read-only inspect over authenticated evidence, then publishes its outcome.
fn execute_inspect(verb: VerbContext<'_>) -> Result<i32, ProcessFailure> {
    let outcome = super::inspect_application::prepare(
        verb.request,
        verb.authenticated,
        verb.runtime_route,
        verb.source,
    );
    verb_publication::publish_outcome(
        verb.request,
        verb.request_sha256,
        verb.plan,
        DispatchRoute::Inspect,
        outcome,
    )
}

/// Prepares one verb that consumes authenticated source state, then publishes its outcome; a
/// refusal carries the source state configuration the verb admitted before it failed.
fn execute_state_route(context: VerbContext<'_>, route: StateRoute) -> Result<i32, ProcessFailure> {
    let mut verb = StateVerb {
        context,
        admitted_source_configuration: None,
    };
    let (dispatch_route, outcome) = match route {
        StateRoute::ApplyOptimizer => (
            DispatchRoute::ApplyOptimizer,
            apply_application::prepare(&mut verb),
        ),
        StateRoute::Train => (DispatchRoute::Train, train_application::prepare(&mut verb)),
        StateRoute::TrainStep => (
            DispatchRoute::TrainStep,
            train_step_application::prepare(&mut verb),
        ),
        StateRoute::ResetNeurons => (
            DispatchRoute::ResetNeurons,
            reset_application::prepare(&mut verb),
        ),
    };
    verb_publication::publish_state_outcome(verb, dispatch_route, outcome)
}

/// The consumed input roles of each route with a fixed role inventory.
const CAPTURED: [(DispatchRoute, &[&str]); 9] = [
    (
        DispatchRoute::Inspect,
        &[
            "parameters",
            "activation_cache",
            "activation_cache_report",
            "gradient_snapshot",
            "gradient_snapshot_report",
            "diagnostic_capture",
            "diagnostic_capture_report",
            "optimizer_state",
            "optimizer_state_tensorpack",
        ],
    ),
    (
        DispatchRoute::DumpActivations,
        &["activation_cache", "activation_cache_report"],
    ),
    (DispatchRoute::Initialize, &["initialization_input"]),
    (
        DispatchRoute::Forward,
        &[
            "parameters",
            "input",
            "target",
            "parameter_state_report",
            "last_reset_event",
        ],
    ),
    (
        DispatchRoute::Backward,
        &[
            "parameters",
            "input",
            "target",
            "parameter_state_report",
            "last_reset_event",
        ],
    ),
    (
        DispatchRoute::BackwardFromCache,
        &[
            "activation_cache",
            "activation_cache_report",
            "parameters",
            "target",
        ],
    ),
    (
        DispatchRoute::ApplyOptimizer,
        &[
            "freeze_selection",
            "gradient_snapshot",
            "gradient_snapshot_report",
            "initialization_record",
            "last_reset_event",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "parameters",
            "neuron_reset_ledger",
        ],
    ),
    (
        DispatchRoute::TrainStep,
        &[
            "parameter_state_report",
            "last_reset_event",
            "freeze_selection",
            "initialization_record",
            "input",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "parameters",
            "neuron_reset_ledger",
            "target",
        ],
    ),
    (
        DispatchRoute::ResetNeurons,
        &[
            "initialization_record",
            "last_reset_event",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "parameter_state_report",
            "parameters",
            "neuron_reset_ledger",
            "reset_selection",
        ],
    ),
];

/// Returns the declared input roles whose authenticated bytes a one-shot route consumes.
pub(super) fn captured_roles(request: &EngineRequest, selection: DispatchSelection) -> Vec<&str> {
    captured_roles_for_surface(request, selection, false)
}

/// Returns the declared input roles whose authenticated bytes a framed session route consumes.
pub(super) fn captured_session_roles(
    request: &EngineRequest,
    selection: DispatchSelection,
) -> Vec<&str> {
    captured_roles_for_surface(request, selection, true)
}

fn captured_roles_for_surface(
    request: &EngineRequest,
    selection: DispatchSelection,
    allow_train_control: bool,
) -> Vec<&str> {
    let route = selection.route();
    // A resident forward sequence consumes its control and every declared step input.
    if route == DispatchRoute::Forward
        && kamerton_host_runner::request_roles::forward_sequence::is_sequence(request)
    {
        return request.inputs().iter().map(|input| input.name()).collect();
    }
    if route == DispatchRoute::Train {
        return request
            .inputs()
            .iter()
            .map(|input| input.name())
            .filter(|name| {
                train_request::SHARED_INPUTS.contains(name)
                    || train_request::step_role(name).is_some()
                    || matches!(*name, "parameter_state_report" | "last_reset_event")
                    || (allow_train_control
                        && *name
                            == kamerton_host_runner::request_roles::train_sequence::CONTROL_ROLE)
            })
            .collect();
    }
    let consumed = CAPTURED
        .iter()
        .find(|(candidate, _)| *candidate == route)
        .map_or(&[][..], |(_, roles)| *roles);
    request
        .inputs()
        .iter()
        .map(|input| input.name())
        .filter(|name| consumed.contains(name))
        .collect()
}

/// Publishes the usage report of a request rust_cubecl refused to dispatch.
pub(super) fn publish_usage_report(
    ordinary: OrdinaryRequest<'_>,
    error: RequestDispatchError,
) -> Result<i32, ProcessFailure> {
    let resolved = if execution_resolution::resolve_execution(
        ordinary.request.requested_execution(),
    )
    .is_ok()
    {
        Some(ordinary.request.requested_execution().clone())
    } else if ordinary.request.requests_fp16() {
        // No descriptor is invented in a build offering no route; no runtime is constructed here.
        execution_resolution::admitted_executions()
            .into_iter()
            .next()
    } else {
        None
    };
    kamerton_runner_support::publish_usage_refusal(
        ordinary,
        error.to_string(),
        resolved,
        (dispatch::ROUTE_ENGINE_ID, |execution| {
            execution_resolution::resolve_execution(execution).is_ok()
        }),
    )
}
