//! Validated OPT-STATE-001 optimizer configuration values.

use super::ConfigurationError;

/// Closed mandatory optimizer variants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerVariant {
    /// Full-width AdamW state.
    AdamW32,
    /// Hybrid blockwise eight-bit AdamW state.
    HybridBlockwiseAdamW8Bit,
}

impl OptimizerVariant {
    /// Returns the exact closed configuration identifier.
    #[must_use]
    pub const fn identifier(self) -> &'static str {
        match self {
            Self::AdamW32 => "adamw32",
            Self::HybridBlockwiseAdamW8Bit => "hybrid_blockwise_adamw8bit",
        }
    }

    pub(super) fn parse(value: &str) -> Result<Self, ConfigurationError> {
        match value {
            "adamw32" => Ok(Self::AdamW32),
            "hybrid_blockwise_adamw8bit" => Ok(Self::HybridBlockwiseAdamW8Bit),
            _ => Err(ConfigurationError::Semantic(
                "optimizer_variant is outside the closed registry",
            )),
        }
    }
}

/// Immutable binary32 optimizer configuration with no implicit defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptimizerConfiguration {
    optimizer_variant: OptimizerVariant,
    learning_rate: f32,
    beta_one: f32,
    beta_two: f32,
    optimizer_epsilon: f32,
    weight_decay: f32,
}

impl OptimizerConfiguration {
    /// Validates binary64 JSON values and materializes their exact binary32 state.
    pub fn new(
        optimizer_variant: OptimizerVariant,
        learning_rate: f64,
        beta_one: f64,
        beta_two: f64,
        optimizer_epsilon: f64,
        weight_decay: f64,
    ) -> Result<Self, ConfigurationError> {
        let learning_rate = materialize(learning_rate, NumericDomain::Positive)?;
        let beta_one = materialize(beta_one, NumericDomain::UnitInterval)?;
        let beta_two = materialize(beta_two, NumericDomain::UnitInterval)?;
        let optimizer_epsilon = materialize(optimizer_epsilon, NumericDomain::Positive)?;
        let weight_decay = materialize(weight_decay, NumericDomain::Nonnegative)?;
        let decay_fraction = (f64::from(learning_rate) * f64::from(weight_decay)) as f32;
        if !decay_fraction.is_finite() || decay_fraction >= 1.0 {
            return Err(ConfigurationError::Semantic(
                "learning_rate times weight_decay must materialize below one",
            ));
        }
        Ok(Self {
            optimizer_variant,
            learning_rate,
            beta_one,
            beta_two,
            optimizer_epsilon,
            weight_decay,
        })
    }

    /// Returns the closed optimizer variant.
    pub const fn optimizer_variant(&self) -> OptimizerVariant {
        self.optimizer_variant
    }

    /// Returns the materialized binary32 learning rate.
    pub const fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    /// Returns the materialized binary32 first moment decay.
    pub const fn beta_one(&self) -> f32 {
        self.beta_one
    }

    /// Returns the materialized binary32 second moment decay.
    pub const fn beta_two(&self) -> f32 {
        self.beta_two
    }

    /// Returns the materialized binary32 optimizer epsilon.
    pub const fn optimizer_epsilon(&self) -> f32 {
        self.optimizer_epsilon
    }

    /// Returns the materialized binary32 decoupled weight decay.
    pub const fn weight_decay(&self) -> f32 {
        self.weight_decay
    }
}

#[derive(Clone, Copy)]
enum NumericDomain {
    Positive,
    UnitInterval,
    Nonnegative,
}

fn materialize(value: f64, domain: NumericDomain) -> Result<f32, ConfigurationError> {
    if !value.is_finite() {
        return Err(ConfigurationError::Semantic(
            "optimizer value must be finite binary64",
        ));
    }
    let materialized = value as f32;
    if !materialized.is_finite() {
        return Err(ConfigurationError::Semantic(
            "optimizer value must materialize as finite binary32",
        ));
    }
    if materialized.to_bits() == 0x8000_0000 {
        return Err(ConfigurationError::Semantic(
            "optimizer value must not materialize as negative zero",
        ));
    }
    let valid = match domain {
        NumericDomain::Positive => materialized > 0.0,
        NumericDomain::UnitInterval => (0.0..1.0).contains(&materialized),
        NumericDomain::Nonnegative => materialized >= 0.0,
    };
    if !valid {
        return Err(ConfigurationError::Semantic(
            "optimizer value is outside its closed numeric domain",
        ));
    }
    Ok(materialized)
}
