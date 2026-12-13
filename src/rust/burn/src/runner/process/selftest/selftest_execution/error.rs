//! Preserve existing execution causes through the private selftest orchestration.

use std::{error::Error, fmt};

#[derive(Debug)]
pub(in crate::process) enum SelftestExecutionError {
    Material(String),
    Execution(Box<dyn Error>),
    Classified(super::super::parameter_authority::Failure),
}

impl SelftestExecutionError {
    pub(in crate::process) fn typed(error: impl Error + 'static) -> Self {
        Self::Execution(Box::new(error))
    }

    pub(in crate::process) fn failure(self) -> super::super::parameter_authority::Failure {
        match self {
            Self::Classified(failure) => failure,
            error => super::super::outcome::execution_failure(error),
        }
    }

    pub(in crate::process) fn from_failure(code: u8, message: String) -> Self {
        Self::Classified((code, message))
    }
}

impl From<String> for SelftestExecutionError {
    fn from(value: String) -> Self {
        Self::Material(value)
    }
}

impl From<&str> for SelftestExecutionError {
    fn from(value: &str) -> Self {
        Self::Material(value.into())
    }
}

impl fmt::Display for SelftestExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Material(message) => formatter.write_str(message),
            Self::Classified((_, message)) => formatter.write_str(message),
            Self::Execution(error) => error.fmt(formatter),
        }
    }
}

impl Error for SelftestExecutionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Execution(error) => Some(error.as_ref()),
            Self::Material(_) | Self::Classified(_) => None,
        }
    }
}
