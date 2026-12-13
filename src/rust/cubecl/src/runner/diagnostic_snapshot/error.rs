//! Typed refusals from explicit rust_cubecl diagnostic snapshot capture.

use core::fmt;

use kamerton_configuration::ConfigurationError;
use kamerton_diagnostics::DiagnosticError;
use kamerton_dtypes::BlockwiseQ8CodecError;

use crate::CubeClGraphError;
use crate::engine::CubeClEngineStateError;
use crate::optimizer::{OptimizerStateAllocationError, OptimizerStateError};

/// One refusal before an immutable rust_cubecl diagnostic snapshot can be published.
#[derive(Debug)]
pub enum CubeClDiagnosticCaptureError {
    /// The runner's configuration and live engine disagree.
    ConfigurationMismatch,
    /// Supplied graph evidence belongs to another generation or has an incomplete inventory.
    RuntimeEvidenceMismatch,
    /// Complete snapshot metadata could not be allocated.
    AllocationFailed,
    /// Parameter materialization refused at the explicit diagnostic boundary.
    EngineState(CubeClEngineStateError),
    /// Retained graph materialization refused at the explicit diagnostic boundary.
    Graph(CubeClGraphError),
    /// Resident optimizer readback refused at the explicit diagnostic boundary.
    OptimizerAllocation(OptimizerStateAllocationError),
    /// Configuration-derived optimizer state mapping refused.
    OptimizerState(OptimizerStateError),
    /// Shared blockwise-q8 decoding refused authenticated optimizer bytes.
    Q8Codec(BlockwiseQ8CodecError),
    /// The shared immutable diagnostic value contract refused captured values.
    Diagnostic(DiagnosticError),
}

impl fmt::Display for CubeClDiagnosticCaptureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConfigurationMismatch => formatter
                .write_str("rust_cubecl diagnostic configuration disagrees with the live engine"),
            Self::RuntimeEvidenceMismatch => formatter.write_str(
                "rust_cubecl diagnostic runtime evidence is incomplete or from another graph",
            ),
            Self::AllocationFailed => {
                formatter.write_str("rust_cubecl diagnostic snapshot allocation failed")
            }
            Self::EngineState(error) => {
                write!(
                    formatter,
                    "rust_cubecl diagnostic parameter readback refused: {error}"
                )
            }
            Self::Graph(error) => {
                write!(
                    formatter,
                    "rust_cubecl diagnostic graph readback refused: {error}"
                )
            }
            Self::OptimizerAllocation(error) => {
                write!(
                    formatter,
                    "rust_cubecl diagnostic optimizer readback refused: {error}"
                )
            }
            Self::OptimizerState(error) => {
                write!(
                    formatter,
                    "rust_cubecl diagnostic optimizer mapping refused: {error}"
                )
            }
            Self::Q8Codec(error) => {
                write!(
                    formatter,
                    "rust_cubecl diagnostic q8 decoding refused: {error}"
                )
            }
            Self::Diagnostic(error) => {
                write!(
                    formatter,
                    "rust_cubecl diagnostic snapshot value refused: {error}"
                )
            }
        }
    }
}

impl std::error::Error for CubeClDiagnosticCaptureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::EngineState(error) => Some(error),
            Self::Graph(error) => Some(error),
            Self::OptimizerAllocation(error) => Some(error),
            Self::OptimizerState(error) => Some(error),
            Self::Q8Codec(error) => Some(error),
            Self::Diagnostic(error) => Some(error),
            Self::ConfigurationMismatch
            | Self::RuntimeEvidenceMismatch
            | Self::AllocationFailed => None,
        }
    }
}

impl From<CubeClEngineStateError> for CubeClDiagnosticCaptureError {
    fn from(value: CubeClEngineStateError) -> Self {
        Self::EngineState(value)
    }
}

impl From<CubeClGraphError> for CubeClDiagnosticCaptureError {
    fn from(value: CubeClGraphError) -> Self {
        Self::Graph(value)
    }
}

impl From<OptimizerStateAllocationError> for CubeClDiagnosticCaptureError {
    fn from(value: OptimizerStateAllocationError) -> Self {
        Self::OptimizerAllocation(value)
    }
}

impl From<OptimizerStateError> for CubeClDiagnosticCaptureError {
    fn from(value: OptimizerStateError) -> Self {
        Self::OptimizerState(value)
    }
}

impl From<kamerton_host_optimizer::resident::ResidentLayoutError> for CubeClDiagnosticCaptureError {
    fn from(value: kamerton_host_optimizer::resident::ResidentLayoutError) -> Self {
        Self::OptimizerState(value.into())
    }
}

impl From<BlockwiseQ8CodecError> for CubeClDiagnosticCaptureError {
    fn from(value: BlockwiseQ8CodecError) -> Self {
        Self::Q8Codec(value)
    }
}

impl From<DiagnosticError> for CubeClDiagnosticCaptureError {
    fn from(value: DiagnosticError) -> Self {
        Self::Diagnostic(value)
    }
}

impl From<ConfigurationError> for CubeClDiagnosticCaptureError {
    fn from(value: ConfigurationError) -> Self {
        Self::Diagnostic(DiagnosticError::Configuration(value))
    }
}
