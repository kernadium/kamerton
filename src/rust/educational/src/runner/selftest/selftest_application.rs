//! Public retained-roster execution with exact common results and truthful unresolved evidence.

use super::super::ArtifactPublicationPlan;
use super::super::operation_error::OperationFailure;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::ProcessFailure;

pub(in crate::runner) fn execute(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<i32, ProcessFailure> {
    execute_prepared(
        request,
        digest,
        plan,
        Some(&mut super::selftest_execution::unresolved_numerical),
    )
}

/// Existing prepared projection; supplied evidence never upgrades the admitted roster or scenario.
pub(in crate::runner) fn execute_prepared(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    provider: Option<&mut kamerton_contracts::v1::SelftestNumericalProvider<'_>>,
) -> Result<i32, ProcessFailure> {
    kamerton_host_runner::selftest::report::publish_prepared_selftest(
        prepare(request),
        provider,
        || {
            OperationFailure::unimplemented(
                "rust_educational full selftest result projection is not activated",
            )
        },
        |result, provider| {
            result
                .report(request, digest, provider)
                .map_err(OperationFailure::io)
        },
        |report| {
            let _receipt = super::super::publish_artifacts(plan, report, Vec::new())
                .map_err(|_| ProcessFailure::IoOrFormat)?;
            Ok(())
        },
        |failure| {
            super::super::publication::verb_publication::publish_failure(
                request, digest, plan, failure,
            )
        },
    )
}

fn prepare(
    request: &EngineRequest,
) -> Result<super::selftest_execution::BoundSelftest, OperationFailure> {
    if request.verb() != "selftest"
        || request
            .configuration()
            .object_members()
            .is_none_or(|members| !members.is_empty())
        || !request.inputs().is_empty()
        || !request.expected_outputs().is_empty()
    {
        return Err(OperationFailure::usage(
            "rust_educational selftest consumes only build-owned fixtures",
        ));
    }
    let inventory =
        super::selftest_fixture::FixtureInventory::load().map_err(OperationFailure::io)?;
    super::selftest_execution::execute(&inventory, request.requested_execution())
        .map_err(OperationFailure::failed)
}
