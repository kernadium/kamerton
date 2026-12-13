//! Typed refusals from read-only diagnostic inspection.

use core::fmt;

use kamerton_configuration::ConfigurationError;

use super::CompletedResetValidationRule;

/// One closed refusal produced before an inspection can be published.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticError {
    /// A snapshot or derived identity is not lowercase SHA-256.
    InvalidIdentity(&'static str),
    /// An immutable numeric series is empty or contains a non-finite value.
    InvalidNumericSeries,
    /// Matrix values do not match positive row-major extents.
    InvalidNumericMatrix,
    /// Optimizer evidence has inconsistent extents or leaves its numeric domain.
    InvalidOptimizerParameterSnapshot,
    /// The engine snapshot belongs to another configuration.
    EngineConfigurationMismatch,
    /// Optimizer evidence was supplied for a graph-only configuration.
    OptimizerEvidenceRequiresTraining,
    /// Engine and optimizer snapshots disagree on configuration, generation, or variant.
    SnapshotBindingMismatch,
    /// The configuration-derived subject roster exceeds its finite implementation bound.
    SubjectRosterOverflow,
    /// A snapshot signal disagrees with its configuration-owned shape.
    SnapshotShapeMismatch(&'static str),
    /// Parameter evidence disagrees with its configuration-owned extent.
    ParameterExtentMismatch,
    /// A q8 codebook does not contain exactly one value per byte code.
    InvalidQ8Codebook,
    /// Optimizer inputs cannot form the next AdamW bias correction.
    InvalidBiasCorrection,
    /// A finite allocation could not be reserved.
    AllocationFailed,
    /// A policy returned more coordinates than the inspected neuron roster contains.
    ResetSelectionCountExceeded,
    /// A policy returned a duplicate or uninspected neuron coordinate.
    InvalidResetSelection,
    /// One closed completed-reset validation rule refused the supplied evidence.
    CompletedResetValidation(CompletedResetValidationRule),
    /// The configuration-owned parameter plan refused a coordinate.
    Configuration(ConfigurationError),
    /// An unreachable closed-registry invariant was violated.
    InternalContract(&'static str),
}

impl From<ConfigurationError> for DiagnosticError {
    fn from(value: ConfigurationError) -> Self {
        Self::Configuration(value)
    }
}

impl fmt::Display for DiagnosticError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(message) = numeric_message(*self)
            .or_else(|| binding_message(*self))
            .or_else(|| resource_message(*self))
        {
            return formatter.write_str(message);
        }
        match self {
            Self::InvalidIdentity(role) => {
                write!(formatter, "{role} identity must be lowercase SHA-256")
            }
            Self::SnapshotShapeMismatch(role) => {
                write!(
                    formatter,
                    "diagnostic {role} shape disagrees with configuration"
                )
            }
            Self::Configuration(error) => write!(formatter, "diagnostic plan refused: {error}"),
            Self::InternalContract(message) => {
                write!(formatter, "diagnostic closed contract failed: {message}")
            }
            Self::CompletedResetValidation(rule) => formatter.write_str(rule.id()),
            Self::InvalidNumericSeries
            | Self::InvalidNumericMatrix
            | Self::InvalidOptimizerParameterSnapshot
            | Self::EngineConfigurationMismatch
            | Self::OptimizerEvidenceRequiresTraining
            | Self::SnapshotBindingMismatch
            | Self::SubjectRosterOverflow
            | Self::ParameterExtentMismatch
            | Self::InvalidQ8Codebook
            | Self::InvalidBiasCorrection
            | Self::AllocationFailed
            | Self::ResetSelectionCountExceeded
            | Self::InvalidResetSelection => {
                formatter.write_str("diagnostic refusal message registry failed")
            }
        }
    }
}

const fn numeric_message(error: DiagnosticError) -> Option<&'static str> {
    match error {
        DiagnosticError::InvalidNumericSeries => {
            Some("diagnostic snapshot series must be nonempty and finite")
        }
        DiagnosticError::InvalidNumericMatrix => {
            Some("diagnostic matrix values must match positive row-major extents")
        }
        DiagnosticError::InvalidOptimizerParameterSnapshot => {
            Some("diagnostic optimizer evidence has invalid extents or values")
        }
        DiagnosticError::InvalidBiasCorrection => {
            Some("diagnostic optimizer inputs cannot form a next bias correction")
        }
        _ => None,
    }
}

const fn binding_message(error: DiagnosticError) -> Option<&'static str> {
    match error {
        DiagnosticError::EngineConfigurationMismatch => {
            Some("diagnostic engine snapshot belongs to another configuration")
        }
        DiagnosticError::OptimizerEvidenceRequiresTraining => {
            Some("diagnostic optimizer evidence requires a training configuration")
        }
        DiagnosticError::SnapshotBindingMismatch => {
            Some("diagnostic snapshots do not share one configuration, generation, and variant")
        }
        DiagnosticError::ParameterExtentMismatch => {
            Some("diagnostic parameter evidence disagrees with its graph shape")
        }
        _ => None,
    }
}

const fn resource_message(error: DiagnosticError) -> Option<&'static str> {
    match error {
        DiagnosticError::SubjectRosterOverflow => {
            Some("diagnostic subject roster exceeds its finite implementation bound")
        }
        DiagnosticError::InvalidQ8Codebook => {
            Some("diagnostic q8 codebook must contain one value per byte code")
        }
        DiagnosticError::AllocationFailed => Some("diagnostic allocation could not be reserved"),
        DiagnosticError::ResetSelectionCountExceeded => {
            Some("diagnostic reset policy selected more members than were inspected")
        }
        DiagnosticError::InvalidResetSelection => {
            Some("diagnostic reset selections must be unique inspected neuron coordinates")
        }
        _ => None,
    }
}

impl std::error::Error for DiagnosticError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),
            _ => None,
        }
    }
}
