//! Explicit per-request batch and optional loss, independent of model identity.

use super::ConfigurationError;

/// Closed GRAPH-001 loss identities.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LossIdentity {
    /// Mean squared error.
    MeanSquaredError,
    /// Softmax cross entropy.
    SoftmaxCrossEntropy,
}

impl LossIdentity {
    pub(super) const fn identifier(self) -> &'static str {
        match self {
            Self::MeanSquaredError => "mean_squared_error",
            Self::SoftmaxCrossEntropy => "softmax_cross_entropy",
        }
    }

    pub(super) fn parse(value: &str) -> Result<Self, ConfigurationError> {
        match value {
            "mean_squared_error" => Ok(Self::MeanSquaredError),
            "softmax_cross_entropy" => Ok(Self::SoftmaxCrossEntropy),
            _ => Err(ConfigurationError::Semantic(
                "loss_identity is outside the closed registry",
            )),
        }
    }
}

/// Immutable validated GRAPH-001 workload values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorkloadConfiguration {
    batch_size: i32,
    loss_identity: Option<LossIdentity>,
}

impl WorkloadConfiguration {
    /// Validates a positive batch extent and the caller's explicit optional loss.
    pub fn new(
        batch_size: i32,
        loss_identity: Option<LossIdentity>,
    ) -> Result<Self, ConfigurationError> {
        if batch_size < 1 {
            return Err(ConfigurationError::Semantic("batch_size must be positive"));
        }
        Ok(Self {
            batch_size,
            loss_identity,
        })
    }

    /// Returns the explicit number of independent examples.
    pub const fn batch_size(&self) -> i32 {
        self.batch_size
    }

    /// Returns the selected loss, or no loss for prediction-only work.
    pub const fn loss_identity(&self) -> Option<LossIdentity> {
        self.loss_identity
    }
}
