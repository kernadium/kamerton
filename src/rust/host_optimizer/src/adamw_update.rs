//! Storage-neutral decay-first AdamW element law with input and result guards.

use crate::configuration::{OptimizerConfiguration, ParameterShapeDescriptor};

use super::OptimizerStepError;
use super::resident::uses_weight_decay;

pub(super) struct AdamWElementUpdate {
    pub(super) master_parameter: f32,
    pub(super) first_moment: f32,
    pub(super) second_moment: f32,
}

/// One element's current values and the independently advanced update-cohort products.
pub(super) struct AdamWElementInput {
    pub(super) master_parameter: f32,
    pub(super) gradient: f32,
    pub(super) first_moment: f32,
    pub(super) second_moment: f32,
    pub(super) first_beta_product: f32,
    pub(super) second_beta_product: f32,
}

pub(super) fn apply_adamw(
    configuration: &OptimizerConfiguration,
    descriptor: &ParameterShapeDescriptor,
    input: AdamWElementInput,
) -> Result<AdamWElementUpdate, OptimizerStepError> {
    require_input(&input)?;

    // OPT-STATE-001 /algorithm_layer_all_engines/common_update:
    // first' = beta_one*first + (1-beta_one)*gradient;
    // second' = beta_two*second + (1-beta_two)*(gradient*gradient).
    let one_minus_beta_one = 1.0 - configuration.beta_one();
    let first_decay = configuration.beta_one() * input.first_moment;
    let first_innovation = one_minus_beta_one * input.gradient;
    let next_first = first_decay + first_innovation;
    let gradient_square = input.gradient * input.gradient;
    let one_minus_beta_two = 1.0 - configuration.beta_two();
    let second_decay = configuration.beta_two() * input.second_moment;
    let second_innovation = one_minus_beta_two * gradient_square;
    let next_second = second_decay + second_innovation;

    // OPT-STATE-001 /algorithm_layer_all_engines/bias_correction uses OPT-AGE-001's advanced products:
    // first_hat = first'/(1-first_beta_product); second_hat analogously.
    let first_correction = 1.0 - input.first_beta_product;
    let second_correction = 1.0 - input.second_beta_product;
    if first_correction <= 0.0 || second_correction <= 0.0 {
        return Err(OptimizerStepError::InvalidNumericDomain("bias correction"));
    }
    let corrected_first = next_first / first_correction;
    let corrected_second = next_second / second_correction;
    // Intrinsic denominator safety: infinity would silently erase a finite adaptive step.
    require_finite(corrected_second, "corrected second moment")?;
    if corrected_second < 0.0 {
        return Err(OptimizerStepError::InvalidNumericDomain(
            "corrected second moment",
        ));
    }
    // OPT-STATE-001 /algorithm_layer_all_engines/common_update:
    // direction = first_hat/(sqrt(second_hat)+epsilon).
    let second_root = corrected_second.sqrt();
    let denominator = second_root + configuration.optimizer_epsilon();
    let direction = corrected_first / denominator;

    // Observe existing operands/results only; absent from ordinary engine builds.
    #[cfg(any(test, feature = "test-support"))]
    crate::elementary_observation::record(
        descriptor.canonical_name(),
        [
            (next_first, first_correction, corrected_first),
            (next_second, second_correction, corrected_second),
            (corrected_second, 0.0, second_root),
            (corrected_first, denominator, direction),
        ],
    );

    // OPT-STATE-001 /algorithm_layer_all_engines/common_update and /decay_policy:
    // parameter' = parameter*(1-learning_rate*weight_decay) - learning_rate*direction;
    // GRAPH-001's output bias has decay multiplier one.
    let decay_fraction = configuration.learning_rate() * configuration.weight_decay();
    let decay_multiplier = if uses_weight_decay(descriptor) {
        1.0 - decay_fraction
    } else {
        1.0
    };
    let decayed = input.master_parameter * decay_multiplier;
    let adaptive_delta = configuration.learning_rate() * direction;
    let next_parameter = decayed - adaptive_delta;
    // All optimizer outputs must be finite before the private update can leave this edge.
    // Optional checks of each arithmetic temporary are not input or algorithm-domain guards.
    require_finite(next_first, "first moment")?;
    require_finite(next_second, "second moment")?;
    require_finite(next_parameter, "master parameter")?;
    Ok(AdamWElementUpdate {
        master_parameter: next_parameter,
        first_moment: next_first,
        second_moment: next_second,
    })
}

fn require_input(input: &AdamWElementInput) -> Result<(), OptimizerStepError> {
    require_finite(input.master_parameter, "master parameter")?;
    require_finite(input.gradient, "gradient")?;
    require_finite(input.first_moment, "first moment")?;
    require_finite(input.second_moment, "second moment")?;
    if input.second_moment < 0.0 {
        return Err(OptimizerStepError::InvalidNumericDomain("second moment"));
    }
    require_advanced_product(input.first_beta_product, "first-beta product")?;
    require_advanced_product(input.second_beta_product, "second-beta product")
}

fn require_advanced_product(value: f32, role: &'static str) -> Result<(), OptimizerStepError> {
    require_finite(value, role)?;
    if !(0.0..1.0).contains(&value) || value.to_bits() == 0x8000_0000 {
        return Err(OptimizerStepError::InvalidNumericDomain(role));
    }
    Ok(())
}

fn require_finite(value: f32, role: &'static str) -> Result<(), OptimizerStepError> {
    if !value.is_finite() {
        return Err(OptimizerStepError::NonFinite(role));
    }
    Ok(())
}

#[cfg(test)]
mod when_adamw_outputs_are_validated_tests;
