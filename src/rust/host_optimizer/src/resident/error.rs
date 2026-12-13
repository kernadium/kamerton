//! Shared declarative trait implementation for resident optimizer-state refusal enums.

/// Implements `From`, `Display`, and `Error` for one resident `OptimizerStateError` enum.
#[macro_export]
macro_rules! impl_resident_state_error_traits {
    (
        $error:ty,
        source: $source_error:ty,
        config_prefix: $config_prefix:literal,
        source_prefix: $source_prefix:literal,
        $(allocation: $allocation_error:ty, allocation_prefix: $allocation_prefix:literal,)?
        static_variants: [ $( $variant:ident => $message:literal ),* $(,)? ]
    ) => {
        impl From<$crate::configuration::ConfigurationError> for $error {
            fn from(value: $crate::configuration::ConfigurationError) -> Self {
                Self::Configuration(value)
            }
        }

        impl From<$source_error> for $error {
            fn from(value: $source_error) -> Self {
                Self::ParameterSource(value)
            }
        }

        $(
            impl From<$allocation_error> for $error {
                fn from(value: $allocation_error) -> Self {
                    Self::Allocation(value)
                }
            }
        )?

        impl From<$crate::resident::ResidentLayoutError> for $error {
            fn from(value: $crate::resident::ResidentLayoutError) -> Self {
                match value {
                    $crate::resident::ResidentLayoutError::ExtentUnrepresentable => {
                        Self::ExtentUnrepresentable
                    }
                    $crate::resident::ResidentLayoutError::ParameterPlanMismatch => {
                        Self::ParameterPlanMismatch
                    }
                    $crate::resident::ResidentLayoutError::AllocationFailed => {
                        Self::AllocationFailed
                    }
                }
            }
        }

        impl core::fmt::Display for $error {
            fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                match self {
                    Self::Configuration(error) => {
                        write!(formatter, "{}{error}", $config_prefix)
                    }
                    Self::ParameterSource(error) => {
                        write!(formatter, "{}{error}", $source_prefix)
                    }
                    $(
                        Self::Allocation(error) => {
                            let _: &$allocation_error = error;
                            write!(formatter, "{}{error}", $allocation_prefix)
                        }
                    )?
                    $(Self::$variant => formatter.write_str($message),)*
                }
            }
        }

        impl std::error::Error for $error {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                match self {
                    Self::Configuration(error) => Some(error),
                    Self::ParameterSource(error) => Some(error),
                    $(
                        Self::Allocation(error) => {
                            let _: &$allocation_error = error;
                            Some(error)
                        }
                    )?
                    $(Self::$variant)|* => None,
                }
            }
        }
    };
}
