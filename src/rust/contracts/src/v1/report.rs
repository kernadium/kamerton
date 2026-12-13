//! Closed engine-report DTOs and exact RFC 8785 report serialization.

use core::fmt;

use super::capabilities::{CapabilitiesResult, CapabilityRegistry};
use super::{ArtifactReference, EngineRequest, ExecutionConfiguration, ProtocolJsonValue};
pub(crate) use serialization::execution_to_json;

mod serialization;
pub use serialization::serialize_report;

/// Successful-operation status.
pub const SUCCESS_STATUS: &str = "success";
/// Reached-operation failure status.
pub const FAILED_STATUS: &str = "failed";
/// Invalid request or configuration status.
pub const USAGE_OR_CONFIGURATION_ERROR_STATUS: &str = "usage_or_configuration_error";
/// Non-finite observation status on every execution route.
pub const NON_FINITE_STATUS: &str = "non_finite";
/// Input, format, checksum, or output-commit failure status.
pub const IO_OR_FORMAT_ERROR_STATUS: &str = "io_or_format_error";
/// Exact capability-refusal status.
pub const CAPABILITY_REFUSED_STATUS: &str = "capability_refused";

/// Successful operation exit code.
pub const SUCCESS_EXIT_CODE: i32 = 0;
/// Reached-operation failure exit code.
pub const FAILED_EXIT_CODE: i32 = 1;
/// Invalid request or configuration exit code.
pub const USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE: i32 = 2;
/// Non-finite observation exit code on every execution route.
pub const NON_FINITE_EXIT_CODE: i32 = 3;
/// Input, format, checksum, or output-commit failure exit code.
pub const IO_OR_FORMAT_ERROR_EXIT_CODE: i32 = 4;
/// Exact capability-refusal exit code.
pub const CAPABILITY_REFUSED_EXIT_CODE: i32 = 5;

/// Reason for a valid request that reached an unfinished operation route.
pub const OPERATION_NOT_IMPLEMENTED_REASON_CODE: &str = "operation_not_implemented";

/// A report-owned error or refusal DTO violates its closed local shape.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReportContractError {
    code: &'static str,
    message: &'static str,
}

impl ReportContractError {
    const fn new(code: &'static str, message: &'static str) -> Self {
        Self { code, message }
    }

    /// Returns the stable local validation-failure identity.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        self.code
    }
}

impl fmt::Display for ReportContractError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message)
    }
}

impl std::error::Error for ReportContractError {}

/// Stable machine reason and human explanation for one failed operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProtocolError {
    reason_code: Box<str>,
    message: Box<str>,
    reached_route: Option<Box<str>>,
}

impl ProtocolError {
    /// Projects the existing configuration-usage reason, including the fixed FP16 recipe law.
    /// This selects no route, hardware fact, execution, or substitute.
    pub fn configuration_usage(
        request: &EngineRequest,
        message: impl Into<Box<str>>,
    ) -> Result<Self, ReportContractError> {
        let reason = if request.requests_fp16() {
            super::FP16_NOT_IN_TRAINING_RECIPE
        } else {
            "invalid_request_or_configuration"
        };
        Self::new(reason, message, None)
    }

    /// Owns one error after enforcing reached-route affinity.
    pub fn new(
        reason_code: impl Into<Box<str>>,
        message: impl Into<Box<str>>,
        reached_route: Option<Box<str>>,
    ) -> Result<Self, ReportContractError> {
        let reason_code = reason_code.into();
        let message = message.into();
        if reason_code.trim().is_empty() || message.trim().is_empty() {
            return Err(ReportContractError::new(
                "empty_protocol_error_field",
                "protocol error reason and message must be nonempty",
            ));
        }
        let operation_not_implemented =
            reason_code.as_ref() == OPERATION_NOT_IMPLEMENTED_REASON_CODE;
        if operation_not_implemented
            && reached_route
                .as_deref()
                .is_none_or(|value| value.trim().is_empty())
        {
            return Err(ReportContractError::new(
                "missing_reached_route",
                "operation_not_implemented requires its reached route",
            ));
        }
        if !operation_not_implemented && reached_route.is_some() {
            return Err(ReportContractError::new(
                "unexpected_reached_route",
                "reached route is reserved for operation_not_implemented",
            ));
        }
        Ok(Self {
            reason_code,
            message,
            reached_route,
        })
    }

    /// Returns the stable failure reason.
    #[must_use]
    pub fn reason_code(&self) -> &str {
        &self.reason_code
    }

    /// Returns the human-readable explanation.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Returns the reached route for an unfinished operation.
    #[must_use]
    pub fn reached_route(&self) -> Option<&str> {
        self.reached_route.as_deref()
    }
}

/// One registered false capability predicate and its refusal explanation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityRefusal {
    reason_code: Box<str>,
    explanation: Box<str>,
    capability_predicate_id: Box<str>,
    predicate_value: bool,
}

impl CapabilityRefusal {
    /// Authenticates a false predicate and its registration-owned reason.
    pub fn new(
        reason_code: impl Into<Box<str>>,
        explanation: impl Into<Box<str>>,
        capability_predicate_id: impl Into<Box<str>>,
        predicate_value: bool,
        registry: &CapabilityRegistry,
    ) -> Result<Self, ReportContractError> {
        let reason_code = reason_code.into();
        let explanation = explanation.into();
        let capability_predicate_id = capability_predicate_id.into();
        if reason_code.trim().is_empty()
            || explanation.trim().is_empty()
            || capability_predicate_id.trim().is_empty()
        {
            return Err(ReportContractError::new(
                "empty_capability_refusal_field",
                "capability refusal fields must be nonempty",
            ));
        }
        if predicate_value {
            return Err(ReportContractError::new(
                "capability_refusal_predicate_true",
                "capability refusal predicate must evaluate false",
            ));
        }
        let registration = registry.require(&capability_predicate_id).map_err(|_| {
            ReportContractError::new(
                "unregistered_capability_refusal_predicate",
                "capability refusal predicate is not registered",
            )
        })?;
        if registration.unsupported_reason_code() != reason_code.as_ref() {
            return Err(ReportContractError::new(
                "capability_refusal_reason_mismatch",
                "capability refusal reason differs from its predicate registration",
            ));
        }
        Ok(Self {
            reason_code,
            explanation,
            capability_predicate_id,
            predicate_value,
        })
    }

    /// Returns the stable refusal reason.
    #[must_use]
    pub fn reason_code(&self) -> &str {
        &self.reason_code
    }

    /// Returns the human explanation.
    #[must_use]
    pub fn explanation(&self) -> &str {
        &self.explanation
    }

    /// Returns the exact registered predicate identity.
    #[must_use]
    pub fn capability_predicate_id(&self) -> &str {
        &self.capability_predicate_id
    }

    /// Returns the predicate value, always false for a valid refusal.
    #[must_use]
    pub const fn predicate_value(&self) -> bool {
        self.predicate_value
    }
}

/// Candidate fields used to construct one deeply immutable engine report.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineReportValues {
    /// Versioned engine-protocol identity.
    pub contract_id: Box<str>,
    /// Caller-provided request identity.
    pub request_id: Box<str>,
    /// RFC 8785 request SHA-256.
    pub request_sha256: Box<str>,
    /// Executed ordinary protocol verb.
    pub verb: Box<str>,
    /// Closed report status.
    pub status: Box<str>,
    /// Matching process exit classification.
    pub exit_code: i32,
    /// Exact execution requested by the caller.
    pub requested_execution: ExecutionConfiguration,
    /// Exact execution selected by the implementation.
    pub resolved_execution: ExecutionConfiguration,
    /// Authenticated input evidence in request order.
    pub inputs: Box<[ArtifactReference]>,
    /// Committed output evidence in declaration order.
    pub outputs: Box<[ArtifactReference]>,
    /// Capability refusal payload when applicable.
    pub refusal: Option<CapabilityRefusal>,
    /// Typed operation error when applicable.
    pub error: Option<ProtocolError>,
    /// Complete capability result for successful capability reports.
    pub capabilities: Option<CapabilitiesResult>,
    /// Implementation and build evidence.
    pub provenance: ProtocolJsonValue,
}

/// Closed, deeply immutable protocol result envelope.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineReport {
    values: EngineReportValues,
}

impl EngineReport {
    /// Owns one already composed report envelope.
    #[must_use]
    pub const fn new(values: EngineReportValues) -> Self {
        Self { values }
    }

    /// Returns the versioned protocol identity.
    #[must_use]
    pub fn contract_id(&self) -> &str {
        &self.values.contract_id
    }

    /// Returns the request identity.
    #[must_use]
    pub fn request_id(&self) -> &str {
        &self.values.request_id
    }

    /// Returns the RFC 8785 request SHA-256.
    #[must_use]
    pub fn request_sha256(&self) -> &str {
        &self.values.request_sha256
    }

    /// Returns the executed verb.
    #[must_use]
    pub fn verb(&self) -> &str {
        &self.values.verb
    }

    /// Returns the closed status.
    #[must_use]
    pub fn status(&self) -> &str {
        &self.values.status
    }

    /// Returns the process exit classification.
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        self.values.exit_code
    }

    /// Returns the requested execution identity.
    #[must_use]
    pub const fn requested_execution(&self) -> &ExecutionConfiguration {
        &self.values.requested_execution
    }

    /// Returns the resolved execution identity.
    #[must_use]
    pub const fn resolved_execution(&self) -> &ExecutionConfiguration {
        &self.values.resolved_execution
    }

    /// Returns authenticated inputs in request order.
    #[must_use]
    pub fn inputs(&self) -> &[ArtifactReference] {
        &self.values.inputs
    }

    /// Returns committed outputs in declaration order.
    #[must_use]
    pub fn outputs(&self) -> &[ArtifactReference] {
        &self.values.outputs
    }

    /// Returns the capability refusal when present.
    #[must_use]
    pub const fn refusal(&self) -> Option<&CapabilityRefusal> {
        self.values.refusal.as_ref()
    }

    /// Returns the typed operation error when present.
    #[must_use]
    pub const fn error(&self) -> Option<&ProtocolError> {
        self.values.error.as_ref()
    }

    /// Returns the capability result when present.
    #[must_use]
    pub const fn capabilities(&self) -> Option<&CapabilitiesResult> {
        self.values.capabilities.as_ref()
    }

    /// Returns implementation and build provenance.
    #[must_use]
    pub const fn provenance(&self) -> &ProtocolJsonValue {
        &self.values.provenance
    }
}

#[cfg(test)]
mod when_capability_refusals_are_serialized_tests;
#[cfg(test)]
mod when_engine_reports_are_serialized;
