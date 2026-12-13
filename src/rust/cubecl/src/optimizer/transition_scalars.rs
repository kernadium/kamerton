//! Optimizer-owned AdamW scalars.

use kamerton_configuration::OptimizerConfiguration;

pub(crate) struct StepScalars {
    pub(crate) learning_rate: f32,
    pub(crate) beta_one: f32,
    pub(crate) beta_two: f32,
    pub(crate) epsilon: f32,
    pub(crate) weight_decay: f32,
}

impl StepScalars {
    pub(crate) const fn new(configuration: &OptimizerConfiguration) -> Self {
        Self {
            learning_rate: configuration.learning_rate(),
            beta_one: configuration.beta_one(),
            beta_two: configuration.beta_two(),
            epsilon: configuration.optimizer_epsilon(),
            weight_decay: configuration.weight_decay(),
        }
    }
}
