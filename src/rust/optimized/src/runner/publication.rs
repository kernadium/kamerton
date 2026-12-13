//! Engine-owned outcome classification; the family publisher owns the byte transaction.

use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, EngineReport, EngineReportValues, EngineRequest, ProtocolError,
    ProtocolJsonValue,
};
use kamerton_host_runner::operation_error::{OperationFailure, OperationFailureClass};
use kamerton_runner_support::ArtifactPublicationPlan;

pub(super) type Members = Vec<(&'static str, Vec<u8>)>;
pub(super) enum Product {
    Ordinary {
        members: Members,
        provenance: ProtocolJsonValue,
    },
    Inline {
        members: Members,
        report: Box<EngineReport>,
    },
}

impl Product {
    pub(super) const fn ordinary(members: Members, provenance: ProtocolJsonValue) -> Self {
        Self::Ordinary {
            members,
            provenance,
        }
    }
}

pub(super) fn provenance() -> ProtocolJsonValue {
    kamerton_runner_support::failure_provenance(None)
}

pub(super) fn success(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    product: Product,
) -> Result<u8, u8> {
    match product {
        Product::Inline { members, report } => {
            let code = u8::try_from(report.exit_code()).map_err(|_| 4)?;
            let mut streams = members
                .into_iter()
                .map(|(name, bytes)| (name, std::io::Cursor::new(bytes)))
                .collect::<Vec<_>>();
            let sources = streams
                .iter_mut()
                .map(|(name, stream)| {
                    kamerton_runner_support::ArtifactPublicationSource::new(*name, stream)
                })
                .collect();
            let _receipt = kamerton_runner_support::publish_artifacts(
                plan,
                &report,
                sources,
                ("rust_optimized", crate::engine::admits_protocol),
            )
            .map_err(|_| 4)?;
            Ok(code)
        }
        Product::Ordinary {
            members,
            provenance,
        } => {
            let _receipt = kamerton_runner_support::publish_success_members(
                request,
                digest,
                plan,
                members,
                provenance,
                ("rust_optimized", crate::engine::admits_protocol),
            )
            .map_err(|_| 4)?;
            Ok(0)
        }
    }
}

pub(super) fn failure(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    failure: OperationFailure,
) -> Result<u8, u8> {
    if unreported_usage(request, &failure) {
        return Ok(2);
    }
    let (status, code, reason) = match failure.class {
        OperationFailureClass::Usage => ("usage_or_configuration_error", 2, usage_reason(request)),
        OperationFailureClass::Io => ("io_or_format_error", 4, "invalid_operation_artifact"),
        OperationFailureClass::NonFinite => ("non_finite", 3, "non_finite"),
        OperationFailureClass::Failed => ("failed", 1, "operation_failed_after_admission"),
        OperationFailureClass::Unimplemented => ("failed", 1, "operation_not_implemented"),
    };
    let reached = matches!(failure.class, OperationFailureClass::Unimplemented)
        .then(|| format!("rust_optimized.{}", request.verb()).into_boxed_str());
    let error = ProtocolError::new(reason, failure.message, reached).map_err(|_| 4)?;
    let report = EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: digest.into(),
        verb: request.verb().into(),
        status: status.into(),
        exit_code: i32::from(code),
        requested_execution: request.requested_execution().clone(),
        // A usage refusal names the local reporter route, never executes a substitute.
        resolved_execution: if matches!(failure.class, OperationFailureClass::Usage)
            && !crate::engine::admits_protocol(request.requested_execution())
        {
            crate::engine::offered_executions().map_err(|_| 4)?[0].to_protocol_execution()
        } else {
            request.requested_execution().clone()
        },
        inputs: request.inputs().into(),
        outputs: Box::new([]),
        refusal: None,
        error: Some(error),
        capabilities: None,
        provenance: provenance(),
    });
    let _receipt = kamerton_runner_support::publish_artifacts(
        plan,
        &report,
        Vec::new(),
        ("rust_optimized", crate::engine::admits_protocol),
    )
    .map_err(|_| 4)?;
    Ok(code)
}

fn unreported_usage(request: &EngineRequest, failure: &OperationFailure) -> bool {
    matches!(failure.class, OperationFailureClass::Usage)
        && !request.requests_fp16()
        && !crate::engine::admits_protocol(request.requested_execution())
}

fn usage_reason(request: &EngineRequest) -> &'static str {
    if request.requests_fp16() {
        kamerton_contracts::v1::FP16_NOT_IN_TRAINING_RECIPE
    } else {
        "invalid_request_or_configuration"
    }
}

impl From<crate::engine::EngineError> for OperationFailure {
    fn from(error: crate::engine::EngineError) -> Self {
        use crate::engine::EngineError;
        match error {
            EngineError::NonFinite
            | EngineError::Kernel(crate::kernels::KernelError::NonFinite) => Self {
                class: OperationFailureClass::NonFinite,
                message: error.to_string(),
            },
            EngineError::Shape
            | EngineError::Authority
            | EngineError::Target
            | EngineError::ForwardState
            | EngineError::Execution => Self::usage(error),
            EngineError::Parameters(error) => error.into(),
            EngineError::TensorPack(error) => Self::io(error),
            _ => Self::failed(error),
        }
    }
}

impl From<super::CompositionError> for OperationFailure {
    fn from(error: super::CompositionError) -> Self {
        match error {
            super::CompositionError::Graph(error) => error.into(),
            super::CompositionError::Authority => Self::usage(error),
            super::CompositionError::State(error) => error.into(),
            super::CompositionError::Reset(error) => error.into(),
            _ => Self::failed(error),
        }
    }
}

#[cfg(test)]
#[test]
fn should_classify_missing_actual_graph_work_as_internal_failure_not_caller_usage() {
    // Given: the exact error emitted by the production skipped/cached projection guard.
    let internal = crate::engine::EngineError::ExecutionInvariant;
    // When: the ordinary report adapter projects the typed failure class.
    let failure = OperationFailure::from(internal);
    // Then: engine-internal missing work is failed, while a supplied foreign route remains usage.
    assert!(matches!(failure.class, OperationFailureClass::Failed));
    let caller = OperationFailure::from(crate::engine::EngineError::Execution);
    assert!(matches!(caller.class, OperationFailureClass::Usage));
}
