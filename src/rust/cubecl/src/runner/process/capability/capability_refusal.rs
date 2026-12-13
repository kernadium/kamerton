//! Capability refusals: exit 5 naming one registered predicate evaluated false, no artifact.

use kamerton_contracts::v1::{
    CAPABILITY_REFUSED_EXIT_CODE, CapabilityRefusal, CapabilityRegistry, EngineRequest,
    ReportContractError,
};

use crate::engine::CubeClRuntimeRoute;

use super::capability_registry::{self, predicate_id, unsupported_reason};
use super::{ArtifactPublicationPlan, outcome_report, publish_artifacts};
use kamerton_runner_support::ProcessFailure;

/// One evaluated-false registered predicate and the human explanation of its refusal.
#[derive(Debug)]
pub(super) struct CapabilityDenial {
    predicate_id: String,
    reason_code: &'static str,
    explanation: String,
}

impl CapabilityDenial {
    /// Binds the refusal to the route-qualified predicate and its registration-owned reason.
    pub(super) fn new(
        route: CubeClRuntimeRoute,
        dtype: Option<&str>,
        kind: &str,
        explanation: impl Into<String>,
    ) -> Self {
        Self {
            predicate_id: predicate_id(route, dtype, kind),
            reason_code: unsupported_reason(kind),
            explanation: explanation.into(),
        }
    }

    /// Authenticates this denial as a report refusal: a registered predicate evaluated false
    /// with its registration-owned reason.
    pub(super) fn refusal(
        self,
        registry: &CapabilityRegistry,
    ) -> Result<CapabilityRefusal, ReportContractError> {
        CapabilityRefusal::new(
            self.reason_code,
            self.explanation,
            self.predicate_id,
            false,
            registry,
        )
    }
}

/// Publishes only the refusal report; the evaluated-false predicate is authenticated first.
pub(super) fn publish(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    denial: CapabilityDenial,
) -> Result<i32, ProcessFailure> {
    publish_with_source(request, request_sha256, plan, denial, None)
}

/// Publishes a capability refusal while retaining authenticated consumed-state provenance.
pub(super) fn publish_with_source(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    denial: CapabilityDenial,
    source: Option<&str>,
) -> Result<i32, ProcessFailure> {
    let registry = capability_registry::registry().map_err(|_| ProcessFailure::IoOrFormat)?;
    let refusal = denial
        .refusal(&registry)
        .map_err(|_| ProcessFailure::IoOrFormat)?;
    let report =
        outcome_report::refusal_report_with_source(request, request_sha256, refusal, source);
    let _receipt =
        publish_artifacts(plan, &report, Vec::new()).map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(CAPABILITY_REFUSED_EXIT_CODE)
}
