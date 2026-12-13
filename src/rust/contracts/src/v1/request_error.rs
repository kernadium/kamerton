//! Typed request parsing failures with protocol-level process classifications.

use core::fmt;

/// Process-level failure class required when request parsing refuses input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequestParseFailureClass {
    /// Malformed JSON, invalid UTF-8, duplicate members, or an exceeded parser resource bound.
    IoOrFormat,
    /// A well-formed JSON value does not match the closed request schema.
    UsageOrConfiguration,
}

/// One typed refusal from the `runner.parse_request` boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequestParseError {
    /// Exact input bytes are not an admitted strict finite JSON document.
    Format(&'static str),
    /// A valid JSON document does not match the closed request-envelope schema.
    Schema(&'static str),
}

impl RequestParseError {
    /// Returns the frozen process-level failure class for this refusal.
    #[must_use]
    pub const fn failure_class(self) -> RequestParseFailureClass {
        match self {
            Self::Format(_) => RequestParseFailureClass::IoOrFormat,
            Self::Schema(_) => RequestParseFailureClass::UsageOrConfiguration,
        }
    }
}

impl fmt::Display for RequestParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(message) => write!(formatter, "request format is invalid: {message}"),
            Self::Schema(message) => write!(formatter, "request schema is invalid: {message}"),
        }
    }
}

impl std::error::Error for RequestParseError {}
