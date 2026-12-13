//! Cohort freeze masks over existing rust_burn arithmetic; no alternate optimizer formula.

use super::{AgeTransition, OptimizerStepScalars, Q8Transition, finite, product_domain};

#[cfg(test)]
mod when_cohorts_are_frozen_tests;
#[cfg(test)]
mod when_q8_blocks_are_frozen_tests;

fn advance_ages(
    current_first: Tensor<1>,
    current_second: Tensor<1>,
    current_count: Tensor<1, Int>,
    expected_count: u64,
    scalars: OptimizerStepScalars,
) -> AgeTransition {
    // product' = beta * product for every all-active OPT-AGE-001 cohort; update_count is receipt
    // metadata only and never enters the bias correction (OPT-STATE-001, OPT-AGE-001).
    let next_first = current_first.clone().mul_scalar(scalars.beta_one());
    let next_second = current_second.clone().mul_scalar(scalars.beta_two());
    let next_count = current_count.clone().add_scalar(1_u64);
    let finite = finite(current_first.clone())
        .bool_and(finite(current_second.clone()))
        .bool_and(finite(next_first.clone()))
        .bool_and(finite(next_second.clone()));
    let status = finite
        .clone()
        .bool_and(product_domain(current_first))
        .bool_and(product_domain(current_second))
        .bool_and(product_domain(next_first.clone()))
        .bool_and(product_domain(next_second.clone()))
        .bool_and(current_count.equal_elem(expected_count))
        .bool_and(next_count.clone().equal_elem(expected_count + 1));
    AgeTransition {
        first_beta_product: next_first,
        second_beta_product: next_second,
        update_count: next_count,
        status,
        finite,
    }
}
use burn::tensor::{Int, Tensor};

pub(crate) fn advance_ages_selected(
    first: Tensor<1>,
    second: Tensor<1>,
    count: Tensor<1, Int>,
    expected_count: u64,
    scalars: OptimizerStepScalars,
    active: Option<Tensor<1>>,
) -> AgeTransition {
    let mut next = advance_ages(
        first.clone(),
        second.clone(),
        count,
        expected_count,
        scalars,
    );
    next.first_beta_product = retain_frozen(next.first_beta_product, &first, active.as_ref());
    next.second_beta_product = retain_frozen(next.second_beta_product, &second, active.as_ref());
    next
}

pub(super) fn retain_frozen<const D: usize>(
    next: Tensor<D>,
    old: &Tensor<D>,
    active: Option<&Tensor<D>>,
) -> Tensor<D> {
    match active {
        Some(mask) => next.mask_where(mask.clone().equal_elem(0.0), old.clone()),
        None => next,
    }
}

pub(super) fn safe_correction<const D: usize>(
    correction: Tensor<D>,
    active: Option<&Tensor<D>>,
) -> Tensor<D> {
    match active {
        Some(mask) => correction.mask_fill(mask.clone().equal_elem(0.0), 1.0),
        None => correction,
    }
}

pub(super) fn retain_q8_blocks(
    mut next: Q8Transition,
    first: (Tensor<2, Int>, Tensor<1>),
    second: (Tensor<2, Int>, Tensor<1>),
    active: Option<Tensor<2>>,
) -> Q8Transition {
    let Some(active) = active else {
        return next;
    };
    let count = active.dims().into_iter().product();
    let mask = active.int();
    (next.first_code, next.first_scale) = super::reset::retain_unchanged_blocks(
        first.0,
        first.1,
        next.first_code,
        next.first_scale,
        mask.clone(),
        count,
    );
    (next.second_code, next.second_scale) = super::reset::retain_unchanged_blocks(
        second.0,
        second.1,
        next.second_code,
        next.second_scale,
        mask,
        count,
    );
    next
}
