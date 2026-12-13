//! Semantic request admission and ordinary-verb execution dispatch.

use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{OrdinaryRouteRules, OrdinarySelection, select_ordinary_route};

use crate::kernels::EducationalExecutionProfile;

use super::{
    super::{RequestDispatchError, request_semantics},
    execution_resolution,
};

/// One closed current PROTOCOL-001 ordinary route, from the family's shared verb table.
pub use kamerton_runner_support::OrdinaryRoute as DispatchRoute;

/// Complete immutable result of successful semantic dispatch, with the educational engine's resolved execution profile.
pub type DispatchSelection = OrdinarySelection<EducationalExecutionProfile>;

/// The engine identity that prefixes every reached-route identity, `rust_educational.<verb>`.
pub(in crate::runner) const ROUTE_ENGINE_ID: &str = "rust_educational";

/// The educational engine's request rules for route selection, applied in this order after the verb lookup.
pub(in crate::runner) const ROUTE_RULES: OrdinaryRouteRules<
    EducationalExecutionProfile,
    RequestDispatchError,
> = OrdinaryRouteRules {
    unsupported_verb: RequestDispatchError::UnsupportedVerb,
    validate_request: request_semantics::validate_request,
    resolve_execution: execution_resolution::resolve_execution,
};

/// Session route rules admit cyclic train_sequence_control while keeping one-shot train closed.
pub(in crate::runner) const SESSION_ROUTE_RULES: OrdinaryRouteRules<
    EducationalExecutionProfile,
    RequestDispatchError,
> = OrdinaryRouteRules {
    unsupported_verb: RequestDispatchError::UnsupportedVerb,
    validate_request: request_semantics::validate_session_request,
    resolve_execution: execution_resolution::resolve_execution,
};

/// Semantically admits one parsed request and executes its exact ordinary route handler.
///
/// Admission is all-or-nothing: the supplied handler is invoked exactly once after the route and
/// execution profile are validated, and is not invoked on refusal. Artifact authentication,
/// engine-state mutation, cancellation, and publication remain responsibilities of the handler.
///
/// # Errors
///
/// Returns a typed usage-or-configuration refusal when any envelope, execution identity,
/// ordinary verb, input-role name, or verb-specific request shape is unsupported.
pub fn dispatch<T>(
    request: &EngineRequest,
    execute: impl FnOnce(DispatchSelection) -> T,
) -> Result<T, RequestDispatchError> {
    select_ordinary_route(request, ROUTE_RULES).map(execute)
}

/// Semantically admits one session-embedded request, including cyclic `train_sequence_control`.
pub(in crate::runner) fn dispatch_session<T>(
    request: &EngineRequest,
    execute: impl FnOnce(DispatchSelection) -> T,
) -> Result<T, RequestDispatchError> {
    select_ordinary_route(request, SESSION_ROUTE_RULES).map(execute)
}
