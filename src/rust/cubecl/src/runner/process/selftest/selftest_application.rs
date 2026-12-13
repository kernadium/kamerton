//! In-progress common execution; no partial six-row selftest success or numerical verdict.

use kamerton_contracts::v1::EngineRequest;

use crate::engine::CubeClRuntimeRoute;

use super::capability_admission::{self, CapabilityRequirement};
use super::operation_failure::OperationFailure;
use super::runtime_adapter;
use super::selftest_execution::BoundSelftest;
use super::selftest_fixture::FixtureInventory;
use super::{ArtifactPublicationPlan, DispatchRoute};
use kamerton_runner_support::ProcessFailure;

pub(super) fn execute(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    runtime_route: CubeClRuntimeRoute,
) -> Result<i32, ProcessFailure> {
    execute_prepared(request, request_sha256, plan, runtime_route, None)
}

/// Parameterizable private composition; the public dispatcher supplies no numerical provider.
pub(super) fn execute_prepared(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    runtime_route: CubeClRuntimeRoute,
    provider: Option<&mut kamerton_contracts::v1::SelftestNumericalProvider<'_>>,
) -> Result<i32, ProcessFailure> {
    kamerton_host_runner::selftest::report::publish_prepared_selftest(
        prepare(request, runtime_route),
        provider,
        || OperationFailure::unimplemented("selftest result projection is not activated"),
        |result, provider| result.report(request, request_sha256, provider),
        |report| {
            let _receipt = super::publish_artifacts(plan, report, Vec::new())
                .map_err(|_| ProcessFailure::IoOrFormat)?;
            Ok(())
        },
        |failure| {
            super::verb_publication::publish_failure(
                request,
                request_sha256,
                plan,
                DispatchRoute::Selftest,
                failure,
            )
        },
    )
}

fn prepare(
    request: &EngineRequest,
    runtime_route: CubeClRuntimeRoute,
) -> Result<BoundSelftest, OperationFailure> {
    capability_admission::admit(runtime_route, CapabilityRequirement::StrictScalar)?;
    let inventory = FixtureInventory::load()?;
    runtime_adapter::run_on_route(runtime_route, "the operation", |device| {
        super::selftest_execution::execute_bound(device, &inventory, request.requested_execution())
    })
}
