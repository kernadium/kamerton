//! Typed refusals for configuration authentication, syntax, and semantics.

use core::fmt;

/// One closed failure produced before a configuration is admitted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConfigurationError {
    /// The containing byte count or digest does not bind the payload.
    Authentication(&'static str),
    /// The payload is not the exact canonical closed JSON representation.
    Syntax(&'static str),
    /// A materialized configuration value leaves its protected domain.
    Semantic(&'static str),
}

impl fmt::Display for ConfigurationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (kind, message) = match self {
            Self::Authentication(message) => ("configuration authentication failed", message),
            Self::Syntax(message) => ("configuration syntax is invalid", message),
            Self::Semantic(message) => ("configuration value is invalid", message),
        };
        write!(formatter, "{kind}: {message}")
    }
}

impl std::error::Error for ConfigurationError {}
