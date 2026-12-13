//! Engine identity adapter for the one shared report-last artifact transaction.
use super::ArtifactPublicationPlan;
use kamerton_contracts::v1::EngineReport;
pub use kamerton_runner_support::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationReceipt,
    ArtifactPublicationSource,
};
/// Publishes the engine's exact admitted report and result streams using shared transaction code.
///
/// # Errors
/// Refuses mismatched request/report/source identities or unsafe/occupied output destinations.
pub fn publish_artifacts(
    plan: &ArtifactPublicationPlan,
    report: &EngineReport,
    sources: Vec<ArtifactPublicationSource<'_>>,
) -> Result<ArtifactPublicationReceipt, ArtifactPublicationError> {
    kamerton_runner_support::publish_artifacts(
        plan,
        report,
        sources,
        ("rust_cubecl", |execution| {
            super::execution_resolution::resolve_execution(execution).is_ok()
        }),
    )
}
