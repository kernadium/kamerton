//! rust_burn-owned outcome classification and ordered publication over the shared byte transaction.

use super::execution;
use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, EngineReport, EngineReportValues, EngineRequest, FAILED_STATUS,
    NON_FINITE_STATUS, ProtocolError, ProtocolJsonValue, USAGE_OR_CONFIGURATION_ERROR_STATUS,
};
use kamerton_runner_support::{ArtifactPublicationPlan, publish_artifacts};

#[cfg(not(any(feature = "cpu", feature = "rocm")))]
pub(super) fn unavailable_runtime(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    failure(
        request,
        digest,
        plan,
        false,
        "this executable has no ROCm implementation",
    )
}

/// Preserve the ordinary process exit after publishing a configuration refusal.
pub(super) fn admitted_configuration<T, E: AsRef<str>>(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    admitted: Result<T, E>,
) -> Result<T, u8> {
    admitted.map_err(|reason| {
        failure(request, digest, plan, true, reason.as_ref()).unwrap_or_else(|code| code)
    })
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
type PreparedPhase =
    std::thread::Result<Result<super::PublishedPhase, super::parameter_authority::Failure>>;

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) struct PreparedPhaseOutcome<'a> {
    pub(super) prepared: PreparedPhase,
    pub(super) panic_message: &'a str,
    pub(super) parameter_source: Option<&'a str>,
}

/// Publish one prepared ordinary graph phase, preserving typed failure and panic classes.
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) fn run_native_phase<F>(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    panic_message: &str,
    run: F,
) -> Result<u8, u8>
where
    F: FnOnce(
        &mut Option<String>,
    ) -> Result<super::PublishedPhase, super::parameter_authority::Failure>,
{
    let mut source = None;
    let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&mut source)));
    prepared_phase(
        request,
        digest,
        plan,
        PreparedPhaseOutcome {
            prepared,
            panic_message,
            parameter_source: source.as_deref(),
        },
    )
}

macro_rules! execute_native_phase {
    ($request:expr, $digest:expr, $plan:expr, $panic_message:expr, [$($unused:expr),* $(,)?], |$source:pat_param| $body:expr $(,)?) => {{
        #[cfg(any(feature = "cpu", feature = "rocm"))]
        {
            $crate::process::outcome::run_native_phase(
                $request,
                $digest,
                $plan,
                $panic_message,
                |$source| $body,
            )
        }
        #[cfg(not(any(feature = "cpu", feature = "rocm")))]
        {
            let _ = ($panic_message, $(&$unused),*);
            $crate::process::outcome::unavailable_runtime($request, $digest, $plan)
        }
    }};
}

/// Publish one prepared ordinary graph phase, preserving typed failure and panic classes.
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) fn prepared_phase(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    outcome: PreparedPhaseOutcome<'_>,
) -> Result<u8, u8> {
    match outcome.prepared {
        Ok(Ok((products, provenance))) => {
            success_with_provenance(request, digest, plan, products, provenance)
        }
        Ok(Err((code, reason))) => state_failure(
            request,
            digest,
            plan,
            code,
            &reason,
            outcome.parameter_source,
        ),
        Err(_) => state_failure(
            request,
            digest,
            plan,
            1,
            outcome.panic_message,
            outcome.parameter_source,
        ),
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
mod nonfinite;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) use nonfinite::has_nonfinite_cause;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod operation;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) use operation::{operation_error, operation_failure};
#[cfg(all(test, feature = "cpu"))]
mod when_nonfinite_execution_is_published_tests;

/// Classify typed execution causes, never display-text substrings or malformed encodings.
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) fn execution_failure(
    error: impl std::error::Error + 'static,
) -> super::parameter_authority::Failure {
    operation_failure(operation_error(error))
}

#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
#[test]
fn should_distinguish_nonfinite_from_domain_and_receipt_failures_when_causes_are_nested() {
    use crate::{BurnGraphBackwardError, OptimizerStepError, runner::BurnTrainingError};
    // Given: nested actual typed causes, not strings that happen to contain 'nonfinite'.
    let nonfinite = BurnTrainingError::OptimizerStep {
        source: OptimizerStepError::NonFiniteStepValue,
    };
    let loss = BurnTrainingError::Backward {
        source: BurnGraphBackwardError::NonFiniteBoundaryValue {
            identity: "loss".into(),
            index: 0,
        },
    };
    // When: ordinary process taxonomy walks the retained cause chain.
    let codes = [
        execution_failure(nonfinite).0,
        execution_failure(loss).0,
        execution_failure(crate::BurnParameterInitializationError::NonFiniteValue).0,
        execution_failure(crate::BurnResidentPredictionError::Preparation(
            crate::BurnParameterInitializationError::NonFiniteValue,
        ))
        .0,
        execution_failure(crate::engine::ActivationCacheError::NonFinite).0,
        execution_failure(crate::optimizer::OptimizerResetError::MaterialProvider(
            crate::optimizer::OptimizerResetMaterialProviderError::NonFiniteValue,
        ))
        .0,
        execution_failure(crate::optimizer::OptimizerResetError::from(
            kamerton_contracts::v1::OptimizerResetRepresentationError::InvalidMaterial(
                "tensor binding",
            ),
        ))
        .0,
        execution_failure(OptimizerStepError::InvalidNumericDomain(
            "nonfinite-looking finite domain",
        ))
        .0,
        execution_failure(OptimizerStepError::InvalidDeviceReceipt("status")).0,
    ];
    // Then: only actual NaN/Inf causes use exit3, on either selected runtime route.
    assert_eq!(codes, [3, 3, 3, 3, 3, 3, 1, 1, 1]);
}

pub(super) fn reached_failure(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    code: u8,
    message: &str,
) -> Result<u8, u8> {
    state_failure(request, digest, plan, code, message, None)
}

pub(super) fn state_failure(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    code: u8,
    message: &str,
    source: Option<&str>,
) -> Result<u8, u8> {
    #[cfg(any(feature = "cpu", feature = "rocm", test))]
    if code == 5 {
        let refusal = super::ordinary_capability::refusal_for_backend(
            message,
            request.requested_execution().backend_id(),
        )
        .map_err(|_| 4_u8)?;
        return capability_refusal_with_source(request, digest, plan, refusal, source);
    }
    let status = match code {
        3 => NON_FINITE_STATUS,
        2 => USAGE_OR_CONFIGURATION_ERROR_STATUS,
        4 => kamerton_contracts::v1::IO_OR_FORMAT_ERROR_STATUS,
        _ => FAILED_STATUS,
    };
    let error = ProtocolError::new("operation_failed", message, None).map_err(|_| 4_u8)?;
    let mut values = values(request, digest);
    values.provenance = provenance(source);
    values.status = status.into();
    values.exit_code = i32::from(code);
    values.error = Some(error);
    let _receipt = publish_artifacts(
        plan,
        &EngineReport::new(values),
        Vec::new(),
        (execution::ENGINE, execution::offered),
    )
    .map_err(|_| 4_u8)?;
    Ok(code)
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) fn success(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    products: Vec<(&str, Vec<u8>)>,
) -> Result<u8, u8> {
    let members = products
        .into_iter()
        .map(kamerton_runner_support::PublishedMember::from)
        .collect();
    success_with_provenance(request, digest, plan, members, provenance(None))
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) fn success_with_provenance(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    products: Vec<kamerton_runner_support::PublishedMember<'_>>,
    provenance: ProtocolJsonValue,
) -> Result<u8, u8> {
    let _receipt = kamerton_runner_support::publish_success_hashed_members(
        request,
        digest,
        plan,
        products,
        provenance,
        (execution::ENGINE, execution::offered),
    )
    .map_err(|_| 4_u8)?;
    Ok(0)
}

#[cfg(any(feature = "cpu", feature = "rocm", test))]
pub(super) fn capability_success(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    product: super::capability_product::Product,
) -> Result<u8, u8> {
    use kamerton_runner_support::ArtifactPublicationSource;
    let mut values = values(request, digest);
    values.outputs = vec![product.reference].into();
    values.capabilities = Some(product.result);
    let mut bytes = std::io::Cursor::new(product.evidence);
    let _receipt = publish_artifacts(
        plan,
        &EngineReport::new(values),
        vec![ArtifactPublicationSource::new(
            "capability_evidence",
            &mut bytes,
        )],
        (execution::ENGINE, execution::offered),
    )
    .map_err(|_| 4_u8)?;
    Ok(0)
}

#[cfg(any(feature = "cpu", feature = "rocm", test))]
pub(super) fn capability_refusal(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    refusal: kamerton_contracts::v1::CapabilityRefusal,
) -> Result<u8, u8> {
    capability_refusal_with_source(request, digest, plan, refusal, None)
}

#[cfg(any(feature = "cpu", feature = "rocm", test))]
fn capability_refusal_with_source(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    refusal: kamerton_contracts::v1::CapabilityRefusal,
    source: Option<&str>,
) -> Result<u8, u8> {
    let mut values = values(request, digest);
    values.provenance = provenance(source);
    values.status = kamerton_contracts::v1::CAPABILITY_REFUSED_STATUS.into();
    values.exit_code = 5;
    values.refusal = Some(refusal);
    let _receipt = publish_artifacts(
        plan,
        &EngineReport::new(values),
        Vec::new(),
        (execution::ENGINE, execution::offered),
    )
    .map_err(|_| 4_u8)?;
    Ok(5)
}

fn values(request: &EngineRequest, digest: &str) -> EngineReportValues {
    EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: digest.into(),
        verb: request.verb().into(),
        status: "success".into(),
        exit_code: 0,
        requested_execution: request.requested_execution().clone(),
        resolved_execution: request.requested_execution().clone(),
        inputs: request.inputs().into(),
        outputs: Box::new([]),
        refusal: None,
        error: None,
        capabilities: None,
        provenance: provenance(None),
    }
}

pub(super) fn failure(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    usage: bool,
    message: &str,
) -> Result<u8, u8> {
    if usage && !request.requests_fp16() && !execution::offered(request.requested_execution()) {
        return Ok(2);
    }
    let (code, status, reason, route) = if usage {
        (
            2,
            USAGE_OR_CONFIGURATION_ERROR_STATUS,
            if request.requests_fp16() {
                kamerton_contracts::v1::FP16_NOT_IN_TRAINING_RECIPE
            } else {
                "invalid_request"
            },
            None,
        )
    } else {
        (
            1,
            FAILED_STATUS,
            "operation_not_implemented",
            Some(format!("rust_burn.{}", request.verb()).into_boxed_str()),
        )
    };
    let error = ProtocolError::new(reason, message, route).map_err(|_| 4)?;
    // An admitted reporter describes only the explicitly recognized FP16 recipe refusal.
    let resolved = if usage && !execution::offered(request.requested_execution()) {
        execution::offerings().into_iter().next().ok_or(2_u8)?
    } else {
        request.requested_execution().clone()
    };
    let report = EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: request_sha256.into(),
        verb: request.verb().into(),
        status: status.into(),
        exit_code: i32::from(code),
        requested_execution: request.requested_execution().clone(),
        resolved_execution: resolved,
        inputs: if usage {
            Box::new([])
        } else {
            request.inputs().into()
        },
        outputs: Box::new([]),
        refusal: None,
        error: Some(error),
        capabilities: None,
        provenance: provenance(None),
    });
    let _receipt = publish_artifacts(
        plan,
        &report,
        Vec::new(),
        (execution::ENGINE, execution::offered),
    )
    .map_err(|_| 4)?;
    Ok(code)
}

pub(super) fn provenance(source: Option<&str>) -> ProtocolJsonValue {
    kamerton_runner_support::failure_provenance(source)
}
