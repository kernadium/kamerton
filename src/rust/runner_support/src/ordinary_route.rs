//! The closed PROTOCOL-001 ordinary-verb table and the all-or-nothing route selection every engine
//! dispatches through.
//!
//! The table maps each protocol verb to one route. Each engine passes its own request rules and
//! execution resolution; what a route does, and which execution an engine resolves, stay with it.

use kamerton_contracts::v1::{EngineRequest, ExecutionConfiguration};

/// One closed current PROTOCOL-001 ordinary route.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrdinaryRoute {
    /// Query capability evidence.
    Capabilities,
    /// Initialize model parameters.
    Initialize,
    /// Execute graph forward.
    Forward,
    /// Execute graph backward.
    Backward,
    /// Execute backward from an authenticated cache artifact.
    BackwardFromCache,
    /// Apply one optimizer update.
    ApplyOptimizer,
    /// Execute one composed training step.
    TrainStep,
    /// Execute a training sequence.
    Train,
    /// Inspect engine state.
    Inspect,
    /// Reset selected dormant units.
    ResetNeurons,
    /// Emit activations.
    DumpActivations,
    /// Execute engine self-test.
    Selftest,
}

impl OrdinaryRoute {
    /// Returns the exact frozen ordinary verb.
    #[must_use]
    pub const fn verb(self) -> &'static str {
        ORDINARY_ROUTES[self as usize].0
    }

    /// Returns the implementation-local reached-route identity, `<engine id>.<verb>`.
    #[must_use]
    pub fn route_id(self, engine_id: &str) -> Box<str> {
        format!("{engine_id}.{}", self.verb()).into_boxed_str()
    }

    /// Returns the route of one frozen ordinary verb, or `None` for any other verb.
    #[must_use]
    pub fn for_verb(verb: &str) -> Option<Self> {
        ORDINARY_ROUTES
            .iter()
            .find_map(|(candidate, route)| (*candidate == verb).then_some(*route))
    }
}

/// Whether `verb` is one of the twelve frozen ordinary verbs.
#[must_use]
pub fn is_ordinary_verb(verb: &str) -> bool {
    OrdinaryRoute::for_verb(verb).is_some()
}

/// One successful semantic dispatch: the ordinary route and the execution the engine resolved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OrdinarySelection<ResolvedExecution> {
    route: OrdinaryRoute,
    resolved_execution: ResolvedExecution,
}

impl<ResolvedExecution: Copy> OrdinarySelection<ResolvedExecution> {
    /// Returns the selected ordinary operation route.
    #[must_use]
    pub const fn route(self) -> OrdinaryRoute {
        self.route
    }

    /// Returns the exact execution the engine resolved for the request.
    #[must_use]
    pub const fn resolved_execution(self) -> ResolvedExecution {
        self.resolved_execution
    }
}

/// One engine's request rules for route selection, in the order the selection applies them.
#[derive(Clone, Copy)]
pub struct OrdinaryRouteRules<ResolvedExecution, Refusal> {
    /// The engine's refusal for a verb outside the ordinary table.
    pub unsupported_verb: Refusal,
    /// The engine's verb-specific request rules for the selected route.
    pub validate_request: fn(&EngineRequest, OrdinaryRoute) -> Result<(), Refusal>,
    /// The engine's resolution of the requested execution to one it offers.
    pub resolve_execution: fn(&ExecutionConfiguration) -> Result<ResolvedExecution, Refusal>,
}

/// Selects the ordinary route of one parsed request, all or nothing.
///
/// The verb must be in the ordinary table, the engine's request rules must admit the request for
/// that route, and the engine must resolve the requested execution, in that order.
///
/// # Errors
///
/// Returns the engine's own refusal from the first rule that refuses the request.
pub fn select_ordinary_route<ResolvedExecution, Refusal>(
    request: &EngineRequest,
    rules: OrdinaryRouteRules<ResolvedExecution, Refusal>,
) -> Result<OrdinarySelection<ResolvedExecution>, Refusal> {
    let route = OrdinaryRoute::for_verb(request.verb()).ok_or(rules.unsupported_verb)?;
    (rules.validate_request)(request, route)?;
    let resolved_execution = (rules.resolve_execution)(request.requested_execution())?;
    Ok(OrdinarySelection {
        route,
        resolved_execution,
    })
}

const ORDINARY_ROUTES: [(&str, OrdinaryRoute); 12] = [
    ("capabilities", OrdinaryRoute::Capabilities),
    ("init", OrdinaryRoute::Initialize),
    ("forward", OrdinaryRoute::Forward),
    ("backward", OrdinaryRoute::Backward),
    ("backward-from-cache", OrdinaryRoute::BackwardFromCache),
    ("apply-optimizer", OrdinaryRoute::ApplyOptimizer),
    ("train-step", OrdinaryRoute::TrainStep),
    ("train", OrdinaryRoute::Train),
    ("inspect", OrdinaryRoute::Inspect),
    ("reset-neurons", OrdinaryRoute::ResetNeurons),
    ("dump-activations", OrdinaryRoute::DumpActivations),
    ("selftest", OrdinaryRoute::Selftest),
];
