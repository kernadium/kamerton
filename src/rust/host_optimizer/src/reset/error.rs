//! Shared domain-neutral refusal kinds across optimizer reset implementations.

use crate::configuration::ConfigurationError;
use kamerton_contracts::v1::OptimizerResetRepresentationError;

/// Refusal category produced by shared reset planning, material, and mapping helpers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResetFailureKind {
    /// One external identity or frozen decision binding is invalid.
    InvalidAuthority(&'static str),
    /// Provider material disagrees with its request, shape, digest, or numeric domain.
    InvalidMaterial(&'static str),
    /// The selection is empty, unordered, duplicated, or outside GRAPH-001.
    InvalidSelection,
    /// A selected coordinate already reached the complete PRNG-001 generation ceiling.
    GenerationExhausted,
    /// A completed reset did not produce one new authenticated parameter generation.
    ParameterGenerationUnchanged,
    /// A checked extent cannot be represented by this target.
    ExtentUnrepresentable,
    /// Complete private candidate allocation failed.
    AllocationFailed,
    /// Parameter plan lookup failed.
    Configuration(ConfigurationError),
}

impl From<ConfigurationError> for ResetFailureKind {
    fn from(value: ConfigurationError) -> Self {
        Self::Configuration(value)
    }
}

impl From<OptimizerResetRepresentationError> for ResetFailureKind {
    fn from(value: OptimizerResetRepresentationError) -> Self {
        match value {
            OptimizerResetRepresentationError::InvalidAuthority(role) => {
                Self::InvalidAuthority(role)
            }
            OptimizerResetRepresentationError::InvalidMaterial(role) => Self::InvalidMaterial(role),
            OptimizerResetRepresentationError::ExtentUnrepresentable => Self::ExtentUnrepresentable,
            OptimizerResetRepresentationError::AllocationFailed => Self::AllocationFailed,
        }
    }
}

/// Implements `From<ResetFailureKind>` for a crate-local `OptimizerResetError` enum.
#[macro_export]
macro_rules! impl_reset_failure_conversion {
    ($error:ty $(, nonfinite => $nonfinite:expr )?) => {
        impl From<$crate::reset::ResetFailureKind> for $error {
            fn from(value: $crate::reset::ResetFailureKind) -> Self {
                match value {
                    $crate::reset::ResetFailureKind::InvalidAuthority(role) => {
                        Self::InvalidAuthority(role)
                    }
                    $(
                        $crate::reset::ResetFailureKind::InvalidMaterial(
                            "nonfinite tensor value",
                        ) => $nonfinite,
                    )?
                    $crate::reset::ResetFailureKind::InvalidMaterial(role) => {
                        Self::InvalidMaterial(role)
                    }
                    $crate::reset::ResetFailureKind::InvalidSelection => Self::InvalidSelection,
                    $crate::reset::ResetFailureKind::GenerationExhausted => {
                        Self::GenerationExhausted
                    }
                    $crate::reset::ResetFailureKind::ParameterGenerationUnchanged => {
                        Self::ParameterGenerationUnchanged
                    }
                    $crate::reset::ResetFailureKind::ExtentUnrepresentable => {
                        Self::ExtentUnrepresentable
                    }
                    $crate::reset::ResetFailureKind::AllocationFailed => Self::AllocationFailed,
                    $crate::reset::ResetFailureKind::Configuration(error) => {
                        Self::ParameterState(error.into())
                    }
                }
            }
        }
    };
}

/// Implements shared conversions, formatting, and `Error` metadata for resident `OptimizerResetError` enums.
#[macro_export]
macro_rules! impl_resident_reset_error_traits {
    ($error:ty, $state_error:ty, $continuity_error:ty, $step_error:ty, $provider_error:ty) => {
        impl From<$state_error> for $error {
            fn from(value: $state_error) -> Self {
                Self::ParameterState(value)
            }
        }

        impl From<$crate::configuration::ConfigurationError> for $error {
            fn from(value: $crate::configuration::ConfigurationError) -> Self {
                Self::ParameterState(value.into())
            }
        }

        impl From<$crate::resident::ResidentLayoutError> for $error {
            fn from(value: $crate::resident::ResidentLayoutError) -> Self {
                Self::ParameterState(value.into())
            }
        }

        impl From<$continuity_error> for $error {
            fn from(value: $continuity_error) -> Self {
                Self::Continuity(value)
            }
        }

        impl From<$step_error> for $error {
            fn from(value: $step_error) -> Self {
                Self::Transition(value)
            }
        }

        impl From<$provider_error> for $error {
            fn from(value: $provider_error) -> Self {
                Self::MaterialProvider(value)
            }
        }

        impl $error {
            fn static_reason_message(&self) -> Option<&'static str> {
                match self {
                    Self::InvalidSelection => Some("reset selection is invalid"),
                    Self::GenerationExhausted => {
                        Some("reset generation exceeds the PRNG-001 domain")
                    }
                    Self::ParameterGenerationUnchanged => {
                        Some("reset did not advance the parameter generation")
                    }
                    Self::ExtentUnrepresentable => {
                        Some("reset extent is not representable on this target")
                    }
                    Self::AllocationFailed => Some("complete reset candidate allocation failed"),
                    _ => None,
                }
            }
        }

        impl core::fmt::Display for $error {
            fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                if let Some(message) = self.static_reason_message() {
                    return formatter.write_str(message);
                }
                match self {
                    Self::InvalidAuthority(role) => {
                        write!(formatter, "invalid reset authority: {role}")
                    }
                    Self::ParameterState(error) => {
                        write!(formatter, "parameter state refused: {error}")
                    }
                    Self::Continuity(error) => {
                        write!(formatter, "reset continuity refused: {error}")
                    }
                    Self::Transition(error) => {
                        write!(formatter, "reset transition refused: {error}")
                    }
                    Self::MaterialProvider(error) => write!(formatter, "{error}"),
                    Self::InvalidMaterial(role) => {
                        write!(formatter, "invalid reset material: {role}")
                    }
                    Self::InvalidSelection
                    | Self::GenerationExhausted
                    | Self::ParameterGenerationUnchanged
                    | Self::ExtentUnrepresentable
                    | Self::AllocationFailed => Ok(()),
                }
            }
        }

        impl std::error::Error for $error {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                match self {
                    Self::ParameterState(error) => Some(error),
                    Self::Continuity(error) => Some(error),
                    Self::Transition(error) => Some(error),
                    Self::MaterialProvider(error) => Some(error),
                    Self::InvalidAuthority(_)
                    | Self::InvalidSelection
                    | Self::GenerationExhausted
                    | Self::InvalidMaterial(_)
                    | Self::ParameterGenerationUnchanged
                    | Self::ExtentUnrepresentable
                    | Self::AllocationFailed => None,
                }
            }
        }
    };
}
