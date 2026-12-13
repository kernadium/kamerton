//! Typed refusals for atomic initial parameter generation.

use core::fmt;

use crate::configuration::ConfigurationError;
use crate::random_number_generation::RandomInputError;

/// One refusal produced before a complete parameter registry can be published.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParameterInitializationError {
    /// The configuration-owned parameter plan refused an operation.
    Configuration(ConfigurationError),
    /// A PRNG address, sampler, or strict-math operation refused.
    Random(RandomInputError),
    /// One tensor or inventory count cannot be represented by this target.
    ExtentUnrepresentable,
    /// Complete engine-owned storage could not be reserved.
    AllocationFailed,
    /// A generated value was nonfinite.
    NonFiniteValue,
    /// Matrix and complete-parameter plan traversal did not agree exactly.
    PlanMismatch,
}

impl From<ConfigurationError> for ParameterInitializationError {
    fn from(value: ConfigurationError) -> Self {
        Self::Configuration(value)
    }
}

impl From<RandomInputError> for ParameterInitializationError {
    fn from(value: RandomInputError) -> Self {
        Self::Random(value)
    }
}

impl fmt::Display for ParameterInitializationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(error) => write!(formatter, "parameter plan refused: {error}"),
            Self::Random(error) => write!(formatter, "parameter randomization refused: {error}"),
            Self::ExtentUnrepresentable => {
                formatter.write_str("parameter extent is not representable on this target")
            }
            Self::AllocationFailed => {
                formatter.write_str("complete parameter storage allocation failed")
            }
            Self::NonFiniteValue => {
                formatter.write_str("initial parameter generation produced a nonfinite value")
            }
            Self::PlanMismatch => {
                formatter.write_str("parameter matrix and inventory plans do not agree")
            }
        }
    }
}

impl std::error::Error for ParameterInitializationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),
            Self::Random(error) => Some(error),
            _ => None,
        }
    }
}

/// Implements `From`, `Display`, and `Error` for engine initialization refusal enums sharing
/// [`ParameterInitializationError`] variants.
#[macro_export]
macro_rules! impl_engine_initialization_error_traits {
    (
        $error:ty,
        extra_fmt: |$formatter:ident| { $( $extra_arm:pat => $extra_expr:block )* }
    ) => {
        impl From<$crate::configuration::ConfigurationError> for $error {
            fn from(value: $crate::configuration::ConfigurationError) -> Self {
                Self::Configuration(value)
            }
        }

        impl From<$crate::random_number_generation::RandomInputError> for $error {
            fn from(value: $crate::random_number_generation::RandomInputError) -> Self {
                Self::Random(value)
            }
        }

        impl From<$crate::ParameterInitializationError> for $error {
            fn from(value: $crate::ParameterInitializationError) -> Self {
                match value {
                    $crate::ParameterInitializationError::Configuration(error) => {
                        Self::Configuration(error)
                    }
                    $crate::ParameterInitializationError::Random(error) => Self::Random(error),
                    $crate::ParameterInitializationError::ExtentUnrepresentable => {
                        Self::ExtentUnrepresentable
                    }
                    $crate::ParameterInitializationError::AllocationFailed => {
                        Self::AllocationFailed
                    }
                    $crate::ParameterInitializationError::NonFiniteValue => Self::NonFiniteValue,
                    $crate::ParameterInitializationError::PlanMismatch => Self::PlanMismatch,
                }
            }
        }

        impl core::fmt::Display for $error {
            fn fmt(&self, $formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                match self {
                    $( $extra_arm => $extra_expr, )*
                    Self::Configuration(error) => core::fmt::Display::fmt(
                        &$crate::ParameterInitializationError::Configuration(*error),
                        $formatter,
                    ),
                    Self::Random(error) => core::fmt::Display::fmt(
                        &$crate::ParameterInitializationError::Random(*error),
                        $formatter,
                    ),
                    Self::ExtentUnrepresentable => core::fmt::Display::fmt(
                        &$crate::ParameterInitializationError::ExtentUnrepresentable,
                        $formatter,
                    ),
                    Self::AllocationFailed => core::fmt::Display::fmt(
                        &$crate::ParameterInitializationError::AllocationFailed,
                        $formatter,
                    ),
                    Self::NonFiniteValue => core::fmt::Display::fmt(
                        &$crate::ParameterInitializationError::NonFiniteValue,
                        $formatter,
                    ),
                    Self::PlanMismatch => core::fmt::Display::fmt(
                        &$crate::ParameterInitializationError::PlanMismatch,
                        $formatter,
                    ),
                }
            }
        }

        impl std::error::Error for $error {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                match self {
                    Self::Configuration(error) => Some(error),
                    Self::Random(error) => Some(error),
                    _ => None,
                }
            }
        }
    };
}
