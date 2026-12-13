//! Exact dtype answers, without truthiness or unknown-to-false conversion.

use super::scalar_validation::CapabilityContractError;
use crate::v1::ProtocolJsonValue;

/// A proven boolean or an explicit absence of a capability claim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CapabilityAnswer {
    /// Evidence resolves this exact positive or negative answer.
    Proven(bool),
    /// The matching dtype predicate row discloses the unavailable proof.
    NotClaimed,
}

impl CapabilityAnswer {
    /// Reads only JSON booleans and the exact string `not_claimed`.
    pub fn from_protocol_json(value: &ProtocolJsonValue) -> Result<Self, CapabilityContractError> {
        match value {
            ProtocolJsonValue::Boolean(value) => Ok(Self::Proven(*value)),
            ProtocolJsonValue::String(value) if value.as_ref() == "not_claimed" => {
                Ok(Self::NotClaimed)
            }
            _ => Err(CapabilityContractError::new(
                "invalid_capability_answer",
                "capability answer must be a JSON boolean or exactly not_claimed",
            )),
        }
    }

    /// Projects the exact wire value; unknown never becomes a boolean.
    #[must_use]
    pub fn to_protocol_json(self) -> ProtocolJsonValue {
        match self {
            Self::Proven(value) => ProtocolJsonValue::Boolean(value),
            Self::NotClaimed => ProtocolJsonValue::String("not_claimed".into()),
        }
    }

    /// Returns a boolean only when that boolean is actually claimed.
    #[must_use]
    pub const fn proven_value(self) -> Option<bool> {
        match self {
            Self::Proven(value) => Some(value),
            Self::NotClaimed => None,
        }
    }
}

impl From<bool> for CapabilityAnswer {
    fn from(value: bool) -> Self {
        Self::Proven(value)
    }
}
