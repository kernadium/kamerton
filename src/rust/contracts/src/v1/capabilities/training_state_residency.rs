//! Training-state residency representation and exact route-denominator mechanics, never residency selection.

use super::CapabilityContractError;
use crate::v1::{ExecutionConfiguration, ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_cryptography::sha256_hex;

/// Closed implementation property; neither hardware evidence nor conformance qualification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrainingStateResidencyStatus {
    /// Ordinary multi-step training retains its working state in the route's execution memory.
    Implemented,
    /// The ordinary route does not yet satisfy the working-state residency property.
    NotStarted,
}

impl TrainingStateResidencyStatus {
    /// Returns the exact wire spelling, with no compatibility aliases.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Implemented => "implemented",
            Self::NotStarted => "not_started",
        }
    }
}

/// One complete route and the engine-selected source/build property for that route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrainingStateResidencyRow {
    resolved_execution: ExecutionConfiguration,
    status: TrainingStateResidencyStatus,
}

impl TrainingStateResidencyRow {
    /// Owns an explicit engine-selected declaration; this does not establish its truth.
    #[must_use]
    pub const fn new(
        resolved_execution: ExecutionConfiguration,
        status: TrainingStateResidencyStatus,
    ) -> Self {
        Self {
            resolved_execution,
            status,
        }
    }

    /// Returns the complete, unabridged execution identity.
    #[must_use]
    pub const fn resolved_execution(&self) -> &ExecutionConfiguration {
        &self.resolved_execution
    }

    /// Returns the engine-selected implementation status.
    #[must_use]
    pub const fn status(&self) -> TrainingStateResidencyStatus {
        self.status
    }

    fn to_json(&self) -> ProtocolJsonValue {
        ProtocolJsonValue::Object(
            vec![
                (
                    "resolved_execution".into(),
                    self.resolved_execution.to_protocol_json(),
                ),
                (
                    "status".into(),
                    ProtocolJsonValue::String(self.status.as_str().into()),
                ),
            ]
            .into_boxed_slice(),
        )
    }
}

/// Required, canonical, exact-one-row-per-admitted-execution inventory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrainingStateResidencyInventory {
    rows: Box<[TrainingStateResidencyRow]>,
}

impl TrainingStateResidencyInventory {
    /// Validates the engine-supplied denominator and sorts by full SHA-256 of RFC8785 execution.
    ///
    /// # Errors
    /// Refuses malformed, duplicate, missing or foreign routes. No engine or status is selected.
    pub fn new(
        admitted_executions: &[ExecutionConfiguration],
        rows: Vec<TrainingStateResidencyRow>,
    ) -> Result<Self, CapabilityContractError> {
        let mut keyed = rows
            .into_iter()
            .map(|row| execution_key(row.resolved_execution()).map(|key| (key, row)))
            .collect::<Result<Vec<_>, _>>()?;
        keyed.sort_by(|left, right| left.0.cmp(&right.0));
        if keyed.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(error(
                "duplicate_residency_route",
                "residency execution keys must be unique",
            ));
        }
        let inventory = Self {
            rows: keyed.into_iter().map(|(_, row)| row).collect(),
        };
        inventory.require_denominator(admitted_executions)?;
        Ok(inventory)
    }

    /// Decodes the closed wire representation and rejects noncanonical row order.
    ///
    /// # Errors
    /// Refuses unknown status, extra/missing fields, incomplete execution or denominator mismatch.
    pub fn decode(
        value: &ProtocolJsonValue,
        admitted_executions: &[ExecutionConfiguration],
    ) -> Result<Self, CapabilityContractError> {
        let ProtocolJsonValue::Array(values) = value else {
            return Err(error(
                "invalid_residency_shape",
                "residency must be an array",
            ));
        };
        let rows = values
            .iter()
            .map(|value| decode_row(value, admitted_executions))
            .collect::<Result<Vec<_>, _>>()?;
        let original = rows.clone();
        let inventory = Self::new(admitted_executions, rows)?;
        if inventory.rows.as_ref() != original {
            return Err(error(
                "noncanonical_residency_order",
                "residency rows must use full execution SHA-256 order",
            ));
        }
        Ok(inventory)
    }

    /// Verifies full execution equality, not merely a digest or partial device key.
    ///
    /// # Errors
    /// Refuses any duplicate, missing or foreign admitted execution.
    pub fn require_denominator(
        &self,
        admitted_executions: &[ExecutionConfiguration],
    ) -> Result<(), CapabilityContractError> {
        for (index, execution) in admitted_executions.iter().enumerate() {
            execution_key(execution)?;
            if admitted_executions[..index].contains(execution) {
                return Err(error(
                    "duplicate_residency_denominator",
                    "admitted execution denominator must be unique",
                ));
            }
        }
        if self.rows.len() != admitted_executions.len()
            || self
                .rows
                .iter()
                .any(|row| !admitted_executions.contains(row.resolved_execution()))
        {
            return Err(error(
                "residency_denominator_mismatch",
                "residency rows must equal the complete admitted execution denominator",
            ));
        }
        Ok(())
    }

    /// Returns canonical complete rows.
    #[must_use]
    pub fn rows(&self) -> &[TrainingStateResidencyRow] {
        &self.rows
    }

    /// Projects the required array; an empty denominator yields an empty array, never omission.
    #[must_use]
    pub fn to_protocol_json(&self) -> ProtocolJsonValue {
        ProtocolJsonValue::Array(
            self.rows
                .iter()
                .map(TrainingStateResidencyRow::to_json)
                .collect(),
        )
    }

    /// Declares default repeatability over these identical complete routes and canonical order.
    ///
    /// This is a target property, not an observed two-run verdict. A retained mismatch or an
    /// evidenced backend without a repeatable option must be handled by its route owner rather
    /// than represented as a successful assessment. No such exception is selected by this leaf.
    #[must_use]
    pub fn default_repeatability_to_protocol_json(&self) -> ProtocolJsonValue {
        ProtocolJsonValue::Array(
            self.rows
                .iter()
                .map(|row| {
                    ProtocolJsonValue::Object(
                        vec![
                            (
                                "resolved_execution".into(),
                                row.resolved_execution().to_protocol_json(),
                            ),
                            (
                                "declaration".into(),
                                ProtocolJsonValue::String("repeatable".into()),
                            ),
                            (
                                "status".into(),
                                ProtocolJsonValue::String("not_assessed".into()),
                            ),
                        ]
                        .into_boxed_slice(),
                    )
                })
                .collect(),
        )
    }
}

fn execution_key(execution: &ExecutionConfiguration) -> Result<String, CapabilityContractError> {
    let value = execution.to_protocol_json();
    let fields = value.object_members().ok_or_else(|| {
        error(
            "invalid_residency_execution",
            "execution must be a complete object",
        )
    })?;
    if fields
        .iter()
        .any(|(_, value)| !matches!(value, ProtocolJsonValue::String(text) if !text.is_empty()))
    {
        return Err(error(
            "invalid_residency_execution",
            "execution identity strings must be nonempty",
        ));
    }
    let bytes = canonicalize_protocol_json(&value).map_err(|_| {
        error(
            "invalid_residency_execution",
            "execution identity must be canonicalizable",
        )
    })?;
    Ok(sha256_hex(&bytes))
}

fn decode_row(
    value: &ProtocolJsonValue,
    admitted_executions: &[ExecutionConfiguration],
) -> Result<TrainingStateResidencyRow, CapabilityContractError> {
    let fields = value
        .object_members()
        .ok_or_else(|| error("invalid_residency_shape", "residency row must be an object"))?;
    let field = |name: &str| {
        fields
            .iter()
            .find(|(key, _)| key.as_ref() == name)
            .map(|(_, value)| value)
    };
    if fields.len() != 2 {
        return Err(error(
            "invalid_residency_shape",
            "residency row must contain only execution and status",
        ));
    }
    let execution = field("resolved_execution")
        .ok_or_else(|| error("invalid_residency_shape", "resolved execution absent"))?;
    let status = match field("status") {
        Some(ProtocolJsonValue::String(text)) if text.as_ref() == "implemented" => {
            TrainingStateResidencyStatus::Implemented
        }
        Some(ProtocolJsonValue::String(text)) if text.as_ref() == "not_started" => {
            TrainingStateResidencyStatus::NotStarted
        }
        _ => {
            return Err(error(
                "invalid_residency_status",
                "residency status must be implemented or not_started",
            ));
        }
    };
    let bytes = canonicalize_protocol_json(execution).map_err(|_| {
        error(
            "invalid_residency_execution",
            "execution must be canonicalizable",
        )
    })?;
    let execution = admitted_executions
        .iter()
        .find(|route| {
            canonicalize_protocol_json(&route.to_protocol_json())
                .ok()
                .as_ref()
                == Some(&bytes)
        })
        .cloned()
        .ok_or_else(|| {
            error(
                "invalid_residency_execution",
                "residency execution must equal a complete admitted eleven-string record",
            )
        })?;
    Ok(TrainingStateResidencyRow::new(execution, status))
}

fn error(code: &'static str, message: &'static str) -> CapabilityContractError {
    CapabilityContractError::new(code, message)
}

#[cfg(test)]
mod when_training_state_residency_is_declared_tests;
