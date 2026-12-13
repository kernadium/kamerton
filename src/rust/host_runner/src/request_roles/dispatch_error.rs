//! Typed semantic refusals from runner request dispatch.

use core::fmt;

pub use kamerton_contracts::v1::ExecutionIdentityField;

/// One all-or-nothing semantic refusal from `runner.dispatch`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequestDispatchError {
    /// The request names a foreign or unsupported protocol contract.
    UnsupportedProtocol,
    /// The request identity violates the frozen lowercase ASCII grammar.
    NoncanonicalRequestId,
    /// The request verb is outside the frozen ordinary-verb denominator.
    UnsupportedVerb,
    /// The declared output directory is empty or whitespace-only.
    EmptyOutputDirectory,
    /// Verb-specific configuration is not a JSON object.
    ConfigurationMustBeObject,
    /// Requests forbid route or dtype substitution.
    SubstitutionNotAllowed,
    /// FP16 is recognized but excluded from the BF16/FP32 training recipe.
    Fp16NotInTrainingRecipe,
    /// One requested execution field contradicts the selected configuration row.
    UnsupportedExecutionIdentity(ExecutionIdentityField),
    /// An input role name violates the frozen lowercase ASCII grammar.
    NoncanonicalInputName,
    /// Two input declarations claim the same role name.
    DuplicateInputName,
    /// One input declaration has a noncanonical contract, media, path, extent, or digest.
    NoncanonicalInputArtifact,
    /// One output declaration has a noncanonical name, contract, media type, or path.
    NoncanonicalOutputArtifact,
    /// Two output declarations claim the same role name.
    DuplicateOutputName,
    /// A capabilities request does not have its exact empty-input, one-output shape.
    InvalidCapabilitiesRequest,
    /// A selftest request does not have its exact empty artifact inventory.
    InvalidSelftestRequest,
    /// An initialization request does not have its exact authority and output inventory.
    InvalidInitializeRequest,
    /// An ordinary forward request contradicts its closed configuration or artifact inventory.
    InvalidForwardRequest(&'static str),
    /// An ordinary backward request contradicts its closed configuration or artifact inventory.
    InvalidBackwardRequest(&'static str),
    /// An ordinary training request contradicts its closed configuration or artifact inventory.
    InvalidTrainingRequest(&'static str),
    /// An ordinary reset request contradicts its closed configuration or artifact inventory.
    InvalidResetRequest(&'static str),
    /// An isolated optimizer request contradicts its closed configuration or artifact inventory.
    InvalidApplyRequest(&'static str),
}

impl fmt::Display for RequestDispatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedProtocol => formatter.write_str("protocol contract is unsupported"),
            Self::NoncanonicalRequestId => formatter.write_str("request_id is not canonical"),
            Self::UnsupportedVerb => formatter.write_str("ordinary verb is unsupported"),
            Self::EmptyOutputDirectory => formatter.write_str("output_directory must be nonempty"),
            Self::ConfigurationMustBeObject => {
                formatter.write_str("configuration must be a JSON object")
            }
            Self::SubstitutionNotAllowed => formatter.write_str("allow_substitution must be false"),
            Self::InvalidForwardRequest(_)
            | Self::InvalidBackwardRequest(_)
            | Self::InvalidResetRequest(_)
            | Self::InvalidApplyRequest(_)
            | Self::InvalidTrainingRequest(_) => format_operation(*self, formatter),
            Self::UnsupportedExecutionIdentity(field) => {
                write!(
                    formatter,
                    "requested execution field {field:?} is unsupported"
                )
            }
            _ => format_remaining(*self, formatter),
        }
    }
}

fn format_remaining(
    error: RequestDispatchError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match error {
        RequestDispatchError::Fp16NotInTrainingRecipe => {
            formatter.write_str(kamerton_contracts::v1::FP16_NOT_IN_TRAINING_RECIPE)
        }
        RequestDispatchError::NoncanonicalInputName => {
            formatter.write_str("input name is not canonical")
        }
        RequestDispatchError::DuplicateInputName => {
            formatter.write_str("input names must be unique")
        }
        RequestDispatchError::NoncanonicalInputArtifact => {
            formatter.write_str("input artifact identity is not canonical")
        }
        RequestDispatchError::NoncanonicalOutputArtifact => {
            formatter.write_str("output artifact identity is not canonical")
        }
        RequestDispatchError::DuplicateOutputName => {
            formatter.write_str("output names must be unique")
        }
        RequestDispatchError::InvalidCapabilitiesRequest
        | RequestDispatchError::InvalidSelftestRequest
        | RequestDispatchError::InvalidInitializeRequest => format_auxiliary(error, formatter),
        _ => unreachable!("dispatch error was formatted by the primary partition"),
    }
}

fn format_auxiliary(
    error: RequestDispatchError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match error {
        RequestDispatchError::InvalidCapabilitiesRequest => {
            formatter.write_str("capabilities request shape is invalid")
        }
        RequestDispatchError::InvalidSelftestRequest => {
            formatter.write_str("selftest request shape is invalid")
        }
        RequestDispatchError::InvalidInitializeRequest => {
            formatter.write_str("init request shape is invalid")
        }
        _ => unreachable!("only auxiliary shape errors reach this partition"),
    }
}

fn format_operation(
    error: RequestDispatchError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let (operation, message) = match error {
        RequestDispatchError::InvalidForwardRequest(message) => ("forward", message),
        RequestDispatchError::InvalidBackwardRequest(message) => ("backward", message),
        RequestDispatchError::InvalidTrainingRequest(message) => ("training", message),
        RequestDispatchError::InvalidResetRequest(message) => ("reset", message),
        RequestDispatchError::InvalidApplyRequest(message) => ("apply-optimizer", message),
        _ => unreachable!("only operation errors reach this partition"),
    };
    write!(formatter, "{operation} request is invalid: {message}")
}

impl std::error::Error for RequestDispatchError {}
