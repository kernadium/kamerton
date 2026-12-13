//! Educational engine binding for the shared request-bound artifact publisher.

use kamerton_contracts::v1::EngineReport;

use super::super::{
    ArtifactPublicationError, ArtifactPublicationPlan, ArtifactPublicationReceipt,
    ArtifactPublicationSource, protocol::execution_resolution,
};

/// Publishes the exact typed result set with the educational engine's execution admission.
///
/// Shared publication validates identities, streams and destinations and commits the report last.
/// The reached-route prefix and execution resolver remain owned by the educational engine.
///
/// # Errors
/// Returns the shared typed refusal for mismatched evidence or failed create-once publication.
pub fn publish_artifacts(
    plan: &ArtifactPublicationPlan,
    report: &EngineReport,
    sources: Vec<ArtifactPublicationSource<'_>>,
) -> Result<ArtifactPublicationReceipt, ArtifactPublicationError> {
    kamerton_runner_support::publish_artifacts(
        plan,
        report,
        sources,
        ("rust_educational", |execution| {
            execution_resolution::resolve_execution(execution).is_ok()
        }),
    )
}
