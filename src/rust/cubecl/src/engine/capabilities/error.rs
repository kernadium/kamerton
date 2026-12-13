//! Typed refusals raised while observing one CubeCL runtime capability context.

use core::fmt;

/// One typed refusal produced while observing a CubeCL runtime capability context.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CubeClCapabilityError {
    /// HIP compiler inputs failed admission before querying or compiling a device witness.
    RuntimeCompilationInputs {
        /// Exact selected-input refusal.
        detail: String,
    },
    /// CubeCL failed to construct a client for the requested device.
    RuntimeUnavailable {
        /// Rust type name identifying the runtime whose initialization unwound.
        runtime_type: &'static str,
    },
    /// rust_cubecl has no reviewed execution route for this CubeCL runtime identity.
    UnsupportedRuntime {
        /// Runtime identity returned by CubeCL.
        runtime_name: &'static str,
    },
    /// The runtime did not expose a usable device identity field.
    MissingDeviceIdentity {
        /// Missing field name.
        field: &'static str,
    },
    /// Runtime name and compilation fingerprint identify different route families.
    RuntimeFingerprintMismatch {
        /// Runtime identity returned by CubeCL.
        runtime_name: &'static str,
        /// Runtime compilation fingerprint returned for the device.
        compilation_fingerprint: String,
    },
    /// Required launch-topology fields were zero or internally inconsistent.
    InvalidRuntimeTopology,
}

impl fmt::Display for CubeClCapabilityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RuntimeCompilationInputs { detail } => {
                write!(formatter, "CubeCL HIP compile inputs refused: {detail}")
            }
            Self::RuntimeUnavailable { runtime_type } => {
                write!(
                    formatter,
                    "CubeCL runtime {runtime_type} could not open the requested device"
                )
            }
            Self::UnsupportedRuntime { runtime_name } => {
                write!(
                    formatter,
                    "rust_cubecl has no reviewed execution route for CubeCL runtime {runtime_name}"
                )
            }
            Self::MissingDeviceIdentity { field } => {
                write!(
                    formatter,
                    "CubeCL runtime did not expose device identity field {field}"
                )
            }
            Self::RuntimeFingerprintMismatch {
                runtime_name,
                compilation_fingerprint,
            } => write!(
                formatter,
                "CubeCL runtime {runtime_name} returned incompatible compilation fingerprint {compilation_fingerprint}"
            ),
            Self::InvalidRuntimeTopology => {
                formatter.write_str("CubeCL runtime returned invalid launch topology")
            }
        }
    }
}

impl std::error::Error for CubeClCapabilityError {}
