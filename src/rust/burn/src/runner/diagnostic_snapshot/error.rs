//! Typed refusals from explicit rust_burn diagnostic snapshot capture.

use core::fmt;

use kamerton_configuration::ConfigurationError;
use kamerton_diagnostics::DiagnosticError;
use kamerton_dtypes::BlockwiseQ8CodecError;

use crate::optimizer::OptimizerStepError;

/// One refusal before an immutable rust_burn diagnostic snapshot can be published.
#[derive(Debug)]
pub enum BurnDiagnosticCaptureError {
    /// The runner configuration and live engine disagree.
    ConfigurationMismatch,
    /// Live generation, inventory, or optimizer authority is inconsistent.
    StateMismatch,
    /// Snapshot metadata could not be allocated.
    AllocationFailed,
    /// Configuration-derived shape or cohort planning refused.
    Configuration(ConfigurationError),
    /// A named device tensor had the wrong shape, dtype, payload, or finite-value domain.
    InvalidDeviceTensor {
        /// Exact semantic tensor name at the refused boundary.
        canonical_name: String,
    },
    /// The existing readback finite-value guard detected NaN or infinity.
    NonFiniteDeviceTensor {
        /// Exact semantic tensor name at the refused boundary.
        canonical_name: String,
    },
    /// Burn refused the single complete snapshot transaction.
    Runtime {
        /// Provider detail retained for diagnosis.
        detail: String,
    },
    /// Existing rust_burn optimizer authority or q8-codebook authentication refused.
    Optimizer(OptimizerStepError),
    /// The shared blockwise-q8 codec refused authenticated resident bytes.
    Q8Codec(BlockwiseQ8CodecError),
    /// The shared immutable diagnostic value contract refused captured values.
    Diagnostic(DiagnosticError),
}

impl fmt::Display for BurnDiagnosticCaptureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(message) = self.fixed_message() {
            return formatter.write_str(message);
        }
        match self {
            Self::ConfigurationMismatch | Self::StateMismatch | Self::AllocationFailed => {
                formatter.write_str("rust_burn diagnostic capture refused")
            }
            Self::Configuration(error) => {
                write!(
                    formatter,
                    "rust_burn diagnostic configuration refused: {error}"
                )
            }
            Self::InvalidDeviceTensor { canonical_name } => write!(
                formatter,
                "rust_burn diagnostic device tensor {canonical_name} is invalid"
            ),
            Self::NonFiniteDeviceTensor { canonical_name } => write!(
                formatter,
                "rust_burn diagnostic device tensor {canonical_name} is nonfinite"
            ),
            Self::Runtime { detail } => {
                write!(formatter, "rust_burn diagnostic readback failed: {detail}")
            }
            Self::Optimizer(error) => {
                write!(
                    formatter,
                    "rust_burn diagnostic optimizer mapping refused: {error}"
                )
            }
            Self::Q8Codec(error) => {
                write!(
                    formatter,
                    "rust_burn diagnostic q8 decoding refused: {error}"
                )
            }
            Self::Diagnostic(error) => {
                write!(
                    formatter,
                    "rust_burn diagnostic snapshot value refused: {error}"
                )
            }
        }
    }
}

impl BurnDiagnosticCaptureError {
    #[cfg(all(test, feature = "cpu"))]
    pub(crate) fn detected_numeric_failure(fault: f32) -> Result<Self, &'static str> {
        let values = [f64::from(fault)];
        let error = kamerton_diagnostics::DiagnosticNumericSeries::new(&values)
            .err()
            .ok_or("nonfinite diagnostic series admitted")?;
        Ok(Self::numeric_refusal(
            error,
            &values,
            "actual retained numeric series",
        ))
    }
    fn fixed_message(&self) -> Option<&'static str> {
        match self {
            Self::ConfigurationMismatch => {
                Some("rust_burn diagnostic configuration disagrees with the live engine")
            }
            Self::StateMismatch => {
                Some("rust_burn diagnostic state has inconsistent authority or inventory")
            }
            Self::AllocationFailed => Some("rust_burn diagnostic snapshot allocation failed"),
            _ => None,
        }
    }

    pub(super) fn numeric_refusal(error: DiagnosticError, values: &[f64], name: &str) -> Self {
        // The existing shared constructor refused. Preserve its actual finite cause without
        // reclassifying empty/shape/domain failures or adding a new numerical validation rule.
        if error == DiagnosticError::InvalidNumericSeries
            && values.iter().any(|value| !value.is_finite())
        {
            Self::NonFiniteDeviceTensor {
                canonical_name: name.into(),
            }
        } else {
            Self::Diagnostic(error)
        }
    }
}

impl std::error::Error for BurnDiagnosticCaptureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),
            Self::Optimizer(error) => Some(error),
            Self::Q8Codec(error) => Some(error),
            Self::Diagnostic(error) => Some(error),
            Self::ConfigurationMismatch
            | Self::StateMismatch
            | Self::AllocationFailed
            | Self::InvalidDeviceTensor { .. }
            | Self::NonFiniteDeviceTensor { .. }
            | Self::Runtime { .. } => None,
        }
    }
}

impl From<ConfigurationError> for BurnDiagnosticCaptureError {
    fn from(value: ConfigurationError) -> Self {
        Self::Configuration(value)
    }
}

impl From<OptimizerStepError> for BurnDiagnosticCaptureError {
    fn from(value: OptimizerStepError) -> Self {
        Self::Optimizer(value)
    }
}

impl From<BlockwiseQ8CodecError> for BurnDiagnosticCaptureError {
    fn from(value: BlockwiseQ8CodecError) -> Self {
        Self::Q8Codec(value)
    }
}

impl From<DiagnosticError> for BurnDiagnosticCaptureError {
    fn from(value: DiagnosticError) -> Self {
        Self::Diagnostic(value)
    }
}

#[cfg(test)]
mod when_numeric_refusals_are_classified_tests {
    use super::*;

    #[test]
    fn should_preserve_empty_refusal_when_existing_series_is_not_nonfinite()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: the actual shared constructor rejects an empty series, not NaN/Inf.
        let error = kamerton_diagnostics::DiagnosticNumericSeries::new(&[]).err();
        // When: the same local cause projection used by captured runtime series runs.
        let observed = BurnDiagnosticCaptureError::numeric_refusal(
            error.ok_or("empty series was admitted")?,
            &[],
            "empty",
        );
        // Then: malformed empty data cannot become a numeric observation or exit3.
        assert!(matches!(
            observed,
            BurnDiagnosticCaptureError::Diagnostic(DiagnosticError::InvalidNumericSeries)
        ));
        Ok(())
    }
}
