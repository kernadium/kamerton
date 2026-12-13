//! Resident kernels for the exact OPT-AGE-001 optimizer-reset transition.

use cubecl::prelude::*;

use super::device_program::{invalid_age_product, nonfinite};
use super::device_status_program::{STATUS_INVALID_DOMAIN, STATUS_NONFINITE, STATUS_OK};

#[cube(launch)]
pub(crate) fn reset_ages_kernel(
    current_first: &Tensor<f32>,
    current_second: &Tensor<f32>,
    current_update_count: &Tensor<u64>,
    selected_cohorts: &Tensor<u8>,
    next_first: &mut Tensor<f32>,
    next_second: &mut Tensor<f32>,
    next_update_count: &mut Tensor<u64>,
    status: &mut Tensor<u64>,
) {
    let cohort = ABSOLUTE_POS;
    if cohort >= current_first.len() {
        terminate!();
    }
    status[cohort] = STATUS_OK;
    let first = current_first[cohort];
    let second = current_second[cohort];
    let selected = selected_cohorts[cohort];
    if invalid_age_product(first) || invalid_age_product(second) || selected > 1_u8 {
        status[cohort] = STATUS_INVALID_DOMAIN;
        terminate!();
    }
    if selected == 0_u8 {
        next_first[cohort] = first;
        next_second[cohort] = second;
    } else {
        next_first[cohort] = 1.0_f32;
        next_second[cohort] = 1.0_f32;
    }
    if cohort == 0 {
        next_update_count[0] = current_update_count[0];
    }
}

#[cube(launch)]
pub(crate) fn fill_positive_zero_binary32(output: &mut Tensor<f32>) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    output[ABSOLUTE_POS] = 0.0_f32;
}

#[cube(launch)]
pub(crate) fn fill_positive_one_binary32(output: &mut Tensor<f32>) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    output[ABSOLUTE_POS] = 1.0_f32;
}

/// Fills fresh signed first-moment codes with the sole zero code 127 (OPT-STATE-001,
/// `kamerton_dtypes::BlockwiseQ8MomentKind::First.zero_code()`).
#[cube(launch)]
pub(crate) fn fill_first_moment_positive_zero_code(output: &mut Tensor<u8>) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    output[ABSOLUTE_POS] = 127_u8;
}

#[cube(launch)]
pub(crate) fn fill_second_moment_zero_code(output: &mut Tensor<u8>) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    output[ABSOLUTE_POS] = 0_u8;
}

#[cube(launch)]
pub(crate) fn fill_zero_unsigned64(output: &mut Tensor<u64>) {
    if ABSOLUTE_POS >= output.len() {
        terminate!();
    }
    output[ABSOLUTE_POS] = 0_u64;
}

#[cube(launch)]
pub(crate) fn reset_parameter_kernel(
    current_parameter: &Tensor<f32>,
    current_first: &Tensor<f32>,
    current_second: &Tensor<f32>,
    replacement_mask: &Tensor<u8>,
    replacement_values: &Tensor<f32>,
    next_parameter: &mut Tensor<f32>,
    next_first: &mut Tensor<f32>,
    next_second: &mut Tensor<f32>,
    status: &mut Tensor<u64>,
) {
    let element = ABSOLUTE_POS;
    if element >= current_parameter.len() {
        terminate!();
    }
    status[element] = STATUS_OK;
    let parameter = current_parameter[element];
    let first = current_first[element];
    let second = current_second[element];
    let selected = replacement_mask[element];
    if nonfinite(parameter) || nonfinite(first) || nonfinite(second) {
        status[element] = STATUS_NONFINITE;
        terminate!();
    }
    if second < 0.0_f32 || selected > 1_u8 {
        status[element] = STATUS_INVALID_DOMAIN;
        terminate!();
    }
    if selected == 0_u8 {
        next_parameter[element] = parameter;
        next_first[element] = first;
        next_second[element] = second;
    } else {
        let replacement = replacement_values[element];
        if nonfinite(replacement) {
            status[element] = STATUS_NONFINITE;
            terminate!();
        }
        next_parameter[element] = replacement;
        next_first[element] = 0.0_f32;
        next_second[element] = 0.0_f32;
    }
}
