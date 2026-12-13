//! Semantic request admission and ordinary-verb execution dispatch for rust_cubecl.

use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::request_roles::train_sequence::TrainAdmissionSurface;
use kamerton_runner_support::{OrdinaryRouteRules, OrdinarySelection, select_ordinary_route};

use crate::engine::CubeClRuntimeRoute;

use super::{RequestDispatchError, execution_resolution, request_semantics};

/// One closed current PROTOCOL-001 ordinary route, from the family's shared verb table.
pub use kamerton_runner_support::OrdinaryRoute as DispatchRoute;

/// Complete immutable result of successful semantic dispatch, with rust_cubecl's resolved runtime route.
pub type DispatchSelection = OrdinarySelection<CubeClRuntimeRoute>;

/// The engine identity that prefixes every reached-route identity, `rust_cubecl.<verb>`.
pub(super) const ROUTE_ENGINE_ID: &str = "rust_cubecl";

/// rust_cubecl's request rules for route selection, applied in this order after the verb lookup.
pub(super) const ROUTE_RULES: OrdinaryRouteRules<CubeClRuntimeRoute, RequestDispatchError> =
    OrdinaryRouteRules {
        unsupported_verb: RequestDispatchError::UnsupportedVerb,
        validate_request: |request, route| {
            request_semantics::validate_for_surface(request, route, TrainAdmissionSurface::OneShot)
        },
        resolve_execution: execution_resolution::resolve_execution,
    };

/// Session route rules allowing `train_sequence_control` on framed `train --session` requests.
pub(super) const SESSION_ROUTE_RULES: OrdinaryRouteRules<CubeClRuntimeRoute, RequestDispatchError> =
    OrdinaryRouteRules {
        unsupported_verb: RequestDispatchError::UnsupportedVerb,
        validate_request: |request, route| {
            request_semantics::validate_for_surface(request, route, TrainAdmissionSurface::Session)
        },
        resolve_execution: execution_resolution::resolve_execution,
    };

/// Semantically admits one parsed request and executes its exact ordinary route handler.
///
/// Admission is all-or-nothing: the supplied handler is invoked exactly once after the route and
/// runtime route are validated, and is not invoked on refusal. Artifact authentication,
/// engine-state construction, and publication remain responsibilities of the handler.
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

/// Semantically admits one framed `--session` request on the session train surface.
pub(super) fn dispatch_session<T>(
    request: &EngineRequest,
    execute: impl FnOnce(DispatchSelection) -> T,
) -> Result<T, RequestDispatchError> {
    select_ordinary_route(request, SESSION_ROUTE_RULES).map(execute)
}
