//! Fixed rust_burn resident optimizer formulas expressed only through Burn tensor arithmetic.
use burn::tensor::{Bool, Int, Tensor};

use super::{OptimizerCohortBroadcast, OptimizerCohortSlice, OptimizerStepScalars};

mod freeze;
mod q8;
mod reset;
pub(crate) use freeze::advance_ages_selected;
pub(crate) use q8::apply_q8_rank_two;
use q8::encode_blocks;
#[cfg(test)]
use q8::{Q8SignKind, decode_blocks};
pub(crate) use reset::{
    ResetAgeInput, ResetBinary32Input, ResetQ8Input, reset_ages, reset_binary32, reset_q8,
};

pub(crate) struct AgeTransition {
    pub(crate) first_beta_product: Tensor<1>,
    pub(crate) second_beta_product: Tensor<1>,
    pub(crate) update_count: Tensor<1, Int>,
    pub(crate) status: Tensor<1, Bool>,
    pub(crate) finite: Tensor<1, Bool>,
}

pub(crate) struct Binary32Transition<const DIMENSION: usize> {
    pub(crate) parameter: Tensor<DIMENSION>,
    pub(crate) first_moment: Tensor<DIMENSION>,
    pub(crate) second_moment: Tensor<DIMENSION>,
    pub(crate) status: Tensor<1, Bool>,
    pub(crate) finite: Tensor<1, Bool>,
}

pub(crate) struct Q8Transition {
    pub(crate) parameter: Tensor<2>,
    pub(crate) first_code: Tensor<2, Int>,
    pub(crate) first_scale: Tensor<1>,
    pub(crate) second_code: Tensor<2, Int>,
    pub(crate) second_scale: Tensor<1>,
    pub(crate) status: Tensor<1, Bool>,
    pub(crate) finite: Tensor<1, Bool>,
}

pub(crate) struct Binary32ProgramInput<const DIMENSION: usize> {
    pub(crate) active_cohorts: Option<Tensor<1>>,
    pub(crate) parameter: Tensor<DIMENSION>,
    pub(crate) gradient: Tensor<DIMENSION>,
    pub(crate) current_first: Tensor<DIMENSION>,
    pub(crate) current_second: Tensor<DIMENSION>,
    pub(crate) next_first_products: Tensor<1>,
    pub(crate) next_second_products: Tensor<1>,
}

pub(crate) struct Q8CurrentMoments {
    pub(crate) first_code: Tensor<2, Int>,
    pub(crate) first_scale: Tensor<1>,
    pub(crate) second_code: Tensor<2, Int>,
    pub(crate) second_scale: Tensor<1>,
    pub(crate) signed_codebook: Tensor<1>,
    pub(crate) unsigned_codebook: Tensor<1>,
}

impl Q8CurrentMoments {
    fn decode(&self, parameter: &Tensor<2>) -> q8::DecodedMoments {
        q8::decode_moments(
            parameter,
            q8::Q8MomentInput::from_borrowed_blocks(
                &self.first_code,
                &self.first_scale,
                &self.signed_codebook,
            ),
            q8::Q8MomentInput::from_borrowed_blocks(
                &self.second_code,
                &self.second_scale,
                &self.unsigned_codebook,
            ),
        )
    }
}

pub(crate) struct Q8ProgramInput {
    pub(crate) active_cohorts: Option<Tensor<1>>,
    pub(crate) parameter: Tensor<2>,
    pub(crate) gradient: Tensor<2>,
    pub(crate) moments: Q8CurrentMoments,
    pub(crate) next_first_products: Tensor<1>,
    pub(crate) next_second_products: Tensor<1>,
}

struct AdamProgramInput<const DIMENSION: usize> {
    active: Option<Tensor<DIMENSION>>,
    parameter: Tensor<DIMENSION>,
    gradient: Tensor<DIMENSION>,
    current_first: Tensor<DIMENSION>,
    current_second: Tensor<DIMENSION>,
    next_first_products: Tensor<DIMENSION>,
    next_second_products: Tensor<DIMENSION>,
}

pub(crate) fn apply_binary32_rank_one(
    input: Binary32ProgramInput<1>,
    cohort: OptimizerCohortSlice,
    scalars: OptimizerStepScalars,
    decayable: bool,
) -> Binary32Transition<1> {
    let active = input
        .active_cohorts
        .map(|mask| product_vector(mask, cohort));
    let first_products = product_vector(input.next_first_products, cohort);
    let second_products = product_vector(input.next_second_products, cohort);
    apply_adamw(
        AdamProgramInput {
            active,
            parameter: input.parameter,
            gradient: input.gradient,
            current_first: input.current_first,
            current_second: input.current_second,
            next_first_products: first_products,
            next_second_products: second_products,
        },
        scalars,
        decayable,
    )
}

pub(crate) fn apply_binary32_rank_two(
    input: Binary32ProgramInput<2>,
    cohort: OptimizerCohortSlice,
    scalars: OptimizerStepScalars,
    decayable: bool,
) -> Binary32Transition<2> {
    let active = input.active_cohorts.map(|mask| {
        input
            .parameter
            .ones_like()
            .mul(product_matrix(mask, cohort))
    });
    let first_products = product_matrix(input.next_first_products, cohort);
    let second_products = product_matrix(input.next_second_products, cohort);
    apply_adamw(
        AdamProgramInput {
            active,
            parameter: input.parameter,
            gradient: input.gradient,
            current_first: input.current_first,
            current_second: input.current_second,
            next_first_products: first_products,
            next_second_products: second_products,
        },
        scalars,
        decayable,
    )
}

fn apply_adamw<const DIMENSION: usize>(
    input: AdamProgramInput<DIMENSION>,
    scalars: OptimizerStepScalars,
    decayable: bool,
) -> Binary32Transition<DIMENSION> {
    let AdamProgramInput {
        active,
        parameter,
        gradient,
        current_first,
        current_second,
        next_first_products,
        next_second_products,
    } = input;
    // first' = beta1*first + (1-beta1)*gradient; second' analogously uses gradient^2.
    // parameter' = parameter*(1-lr*decay) - lr*first_hat/(sqrt(second_hat)+epsilon).
    // The output bias is the sole nondecayable GRAPH-001 role (OPT-STATE-001).
    let gradient_square = gradient.clone().mul(gradient.clone());
    let next_first =
        advance_first_moment(current_first.clone(), gradient.clone(), scalars.beta_one());
    let next_second = current_second
        .clone()
        .mul_scalar(scalars.beta_two())
        .add(gradient_square.mul_scalar(1.0 - scalars.beta_two()));
    let produced_moments_finite = finite(next_first.clone()).bool_and(finite(next_second.clone()));
    let next_first = freeze::retain_frozen(next_first, &current_first, active.as_ref());
    let next_second = freeze::retain_frozen(next_second, &current_second, active.as_ref());
    let first_correction = next_first_products
        .ones_like()
        .sub(next_first_products.clone());
    let second_correction = next_second_products
        .ones_like()
        .sub(next_second_products.clone());
    let first_correction = freeze::safe_correction(first_correction, active.as_ref());
    let second_correction = freeze::safe_correction(second_correction, active.as_ref());
    let corrected_first = next_first.clone().div(first_correction.clone());
    let corrected_second = next_second.clone().div(second_correction.clone());
    // OPT-STATE-001 denominator safety: infinity would silently erase the adaptive step.
    let corrected_second_finite = finite(corrected_second.clone());
    let adaptive = corrected_first.div(corrected_second.sqrt().add_scalar(scalars.epsilon()));
    let next_parameter = advance_parameter(parameter.clone(), adaptive, scalars, decayable);
    let produced_parameter_finite = finite(next_parameter.clone());
    let next_parameter = freeze::retain_frozen(next_parameter, &parameter, active.as_ref());
    let finite = finite(parameter)
        .bool_and(finite(gradient))
        .bool_and(finite(current_first))
        .bool_and(finite(current_second.clone()))
        .bool_and(finite(next_first_products.clone()))
        .bool_and(finite(next_second_products.clone()))
        .bool_and(corrected_second_finite)
        .bool_and(produced_moments_finite)
        .bool_and(produced_parameter_finite);
    let status = finite
        .clone()
        .bool_and(current_second.greater_equal_elem(0.0).all())
        .bool_and(product_domain(next_first_products))
        .bool_and(product_domain(next_second_products))
        .bool_and(first_correction.greater_elem(0.0).all())
        .bool_and(second_correction.greater_elem(0.0).all())
        .bool_and(next_second.clone().greater_equal_elem(0.0).all());
    Binary32Transition {
        parameter: next_parameter,
        first_moment: next_first,
        second_moment: next_second,
        status,
        finite,
    }
}

fn advance_first_moment<const DIMENSION: usize>(
    current_first: Tensor<DIMENSION>,
    gradient: Tensor<DIMENSION>,
    beta_one: f32,
) -> Tensor<DIMENSION> {
    current_first
        .mul_scalar(beta_one)
        .add(gradient.mul_scalar(1.0 - beta_one))
}

fn advance_parameter<const DIMENSION: usize>(
    parameter: Tensor<DIMENSION>,
    adaptive: Tensor<DIMENSION>,
    scalars: OptimizerStepScalars,
    decayable: bool,
) -> Tensor<DIMENSION> {
    let decayed = if decayable {
        parameter.mul_scalar(1.0 - scalars.learning_rate() * scalars.weight_decay())
    } else {
        parameter
    };
    decayed.sub(adaptive.mul_scalar(scalars.learning_rate()))
}

fn product_vector(products: Tensor<1>, cohort: OptimizerCohortSlice) -> Tensor<1> {
    debug_assert_eq!(cohort.broadcast(), OptimizerCohortBroadcast::Vector);
    products.slice(cohort.start()..cohort.start() + cohort.count())
}

fn product_matrix(products: Tensor<1>, cohort: OptimizerCohortSlice) -> Tensor<2> {
    let products = products.slice(cohort.start()..cohort.start() + cohort.count());
    match cohort.broadcast() {
        OptimizerCohortBroadcast::Rows => products.reshape([cohort.count(), 1]),
        OptimizerCohortBroadcast::Columns => products.reshape([1, cohort.count()]),
        OptimizerCohortBroadcast::Vector => {
            debug_assert!(
                false,
                "rank-two parameter cannot use vector cohort broadcast"
            );
            products.reshape([cohort.count(), 1])
        }
    }
}

fn finite<const DIMENSION: usize>(tensor: Tensor<DIMENSION>) -> Tensor<1, Bool> {
    tensor.is_finite().all()
}

fn valid_product<const DIMENSION: usize>(tensor: Tensor<DIMENSION>) -> Tensor<1, Bool> {
    finite(tensor.clone()).bool_and(product_domain(tensor))
}

fn product_domain<const DIMENSION: usize>(tensor: Tensor<DIMENSION>) -> Tensor<1, Bool> {
    canonical_nonnegative(tensor.clone())
        .bool_and(tensor.lower_equal_elem(1.0))
        .all()
}

fn canonical_nonnegative<const DIMENSION: usize>(
    tensor: Tensor<DIMENSION>,
) -> Tensor<DIMENSION, Bool> {
    tensor
        .clone()
        .greater_elem(0.0)
        .bool_or(positive_zero(tensor))
}

fn positive_zero<const DIMENSION: usize>(tensor: Tensor<DIMENSION>) -> Tensor<DIMENSION, Bool> {
    tensor
        .clone()
        .equal_elem(0.0)
        .bool_and(tensor.recip().greater_elem(0.0))
}

#[cfg(test)]
mod when_adamw32_step_is_applied_tests;
#[cfg(test)]
mod when_corrected_second_moment_overflows_tests;
#[cfg(test)]
mod when_hard_q8_cases_are_exercised_tests;
#[cfg(test)]
mod when_nonfinite_outputs_are_produced_tests;
#[cfg(test)]
mod when_q8_moment_is_encoded_tests;
#[cfg(all(test, feature = "rocm"))]
pub(crate) use when_adamw32_step_is_applied_tests::assert_adamw32_known_answer_on;
#[cfg(all(test, feature = "rocm"))]
pub(crate) use when_q8_moment_is_encoded_tests::assert_signed_zero_encoding_on;
