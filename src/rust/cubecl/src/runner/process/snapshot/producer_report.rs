//! CubeCL consumer admission and refusal mapping for the shared successful report decoder.

use super::operation_failure::OperationFailure;
use kamerton_contracts::v1::{
    ArtifactReference, ExecutionConfiguration, ProtocolJsonValue, SuccessfulProducerReport,
    SuccessfulProducerReportDecodeError,
};

/// Why a supplied producer report cannot bind the consumer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ProducerReportError {
    /// Malformed bytes (authentication refusal, exit 4).
    Malformed(&'static str),
    /// Valid bytes that do not bind this consumer (usage refusal, exit 2).
    Unbound(&'static str),
}

impl From<SuccessfulProducerReportDecodeError> for ProducerReportError {
    fn from(error: SuccessfulProducerReportDecodeError) -> Self {
        match error {
            SuccessfulProducerReportDecodeError::Malformed(reason) => Self::Malformed(reason),
            SuccessfulProducerReportDecodeError::Unbound(reason) => Self::Unbound(reason),
        }
    }
}

impl ProducerReportError {
    pub(super) fn into_failure(self) -> OperationFailure {
        match self {
            Self::Malformed(reason) => OperationFailure::io(reason),
            Self::Unbound(reason) => OperationFailure::usage(reason),
        }
    }
}

/// Authenticated representation with engine-owned consumption policy.
#[derive(Debug)]
pub(super) struct ProducerReport(SuccessfulProducerReport);

impl ProducerReport {
    pub(super) fn decode(bytes: &[u8]) -> Result<Self, ProducerReportError> {
        SuccessfulProducerReport::decode(bytes)
            .map(Self)
            .map_err(Into::into)
    }

    pub(super) fn verb(&self) -> &str {
        self.0.verb()
    }

    pub(super) fn require_execution(
        &self,
        execution: &ExecutionConfiguration,
    ) -> Result<(), ProducerReportError> {
        if self.0.requested_execution() != execution || self.0.resolved_execution() != execution {
            return Err(ProducerReportError::Unbound(
                "gradient producer execution differs",
            ));
        }
        Ok(())
    }

    pub(super) fn input(&self, role: &str) -> Option<&ArtifactReference> {
        self.0.input(role)
    }

    pub(super) fn output(&self, role: &str) -> Option<&ArtifactReference> {
        self.0.output(role)
    }

    pub(super) fn provenance(&self, member: &str) -> Option<&ProtocolJsonValue> {
        self.0.provenance(member)
    }

    pub(super) fn shared(&self) -> &SuccessfulProducerReport {
        &self.0
    }
}
