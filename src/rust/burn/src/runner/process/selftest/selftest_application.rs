//! Actual six-row retained-roster execution with honest unresolved numerical evidence.

use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation, authenticate_inputs};

pub(super) fn execute(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    execute_prepared(invocation, request, digest, plan, None)
}

/// Prepared private operation only; public execution never supplies an evaluator implicitly.
pub(super) fn execute_prepared(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    #[cfg(any(feature = "cpu", feature = "rocm"))] provider: Option<
        &mut kamerton_contracts::v1::SelftestNumericalProvider<'_>,
    >,
    #[cfg(not(any(feature = "cpu", feature = "rocm")))] _provider: Option<
        &mut kamerton_contracts::v1::SelftestNumericalProvider<'_>,
    >,
) -> Result<u8, u8> {
    if !request.inputs().is_empty() {
        return super::outcome::failure(
            request,
            digest,
            plan,
            true,
            "Burn selftest consumes only its authenticated build-owned fixtures",
        );
    }
    authenticate_inputs(invocation.request_path(), request, &[]).map_err(|_| 4_u8)?;
    let inventory = match super::selftest_fixture::FixtureInventory::load_for_execution(
        request.requested_execution().clone(),
    ) {
        Ok(inventory) => inventory,
        Err(error) => return super::outcome::reached_failure(request, digest, plan, 4, &error),
    };
    let rows = match super::selftest_execution::common(&inventory) {
        Ok(rows) => rows,
        Err(error) => return super::outcome::reached_failure(request, digest, plan, 1, &error),
    };
    if let Err(error) = super::selftest_execution::require_common(&rows) {
        return super::outcome::reached_failure(request, digest, plan, 1, &error);
    }
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    {
        let result = match prepare_native(&inventory, rows) {
            Ok(result) => result,
            Err((code, error)) => {
                return super::outcome::reached_failure(request, digest, plan, code, &error);
            }
        };
        if let Some(provider) = provider {
            return publish_prepared(request, digest, plan, &result, provider);
        }
        // Burn has no reviewed elementary-route/catalog binding for these generating assets.
        // Authenticate their real slots; never substitute calibrated grading or another route.
        publish_prepared(
            request,
            digest,
            plan,
            &result,
            &mut |row, outputs, tolerances| {
                result.unresolved_numerical(&inventory, row, outputs, tolerances)
            },
        )
    }
    #[cfg(not(any(feature = "cpu", feature = "rocm")))]
    super::outcome::reached_failure(
        request,
        digest,
        plan,
        1,
        "Burn native selftest execution is not compiled",
    )
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn publish_prepared(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    result: &super::selftest_execution::NativeSelftest,
    provider: &mut kamerton_contracts::v1::SelftestNumericalProvider<'_>,
) -> Result<u8, u8> {
    let report = match result.report(request, digest, provider) {
        Ok(report) => report,
        Err(error) => return super::outcome::reached_failure(request, digest, plan, 4, &error),
    };
    let code = u8::try_from(report.exit_code()).map_err(|_| 4_u8)?;
    let _receipt = kamerton_runner_support::publish_artifacts(
        plan,
        &report,
        Vec::new(),
        (super::execution::ENGINE, super::execution::offered),
    )
    .map_err(|_| 4_u8)?;
    Ok(code)
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn prepare_native(
    inventory: &super::selftest_fixture::FixtureInventory,
    common: Vec<super::selftest_execution::CommonResult>,
) -> Result<super::selftest_execution::NativeSelftest, super::parameter_authority::Failure> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::selftest_execution::execute_native(inventory, common)
    }));
    result.unwrap_or_else(|_| Err((1, "Burn native selftest execution panicked".into())))
}
