//! Manual resident CubeCL kernels for the exact OPT-STATE-001 transition law.

use cubecl::prelude::*;

use super::device_codec_program::{encode_signed, encode_unsigned};

use super::device_status_program::{
    STATUS_INVALID_DOMAIN, STATUS_NONFINITE, STATUS_OK, STATUS_UPDATE_COUNT_EXHAUSTED,
};
// Contract: OPT-STATE-001 fixes 256 logical elements per q8 block.
const Q8_BLOCK_SIZE: usize = 256;
// Contract: IEEE binary32 uses bit 31 as its sign bit.
const BINARY32_SIGN_BIT: u32 = 2_147_483_648;
// Contract: the update receipt is the complete unsigned-64 domain maximum.
const UPDATE_COUNT_MAXIMUM: u64 = 18_446_744_073_709_551_615;
// Wire discriminants mirrored from device_bindings across the host/device isolation boundary;
// step_launch verifies exact parity at compile time.
pub(crate) const COHORT_STRIDE_IDENTITY: u32 = 0;
pub(crate) const COHORT_STRIDE_ROW: u32 = 1;
pub(crate) const COHORT_STRIDE_COLUMN: u32 = 2;

#[cube]
fn is_valid_cohort_stride_mode(stride_mode: u32, stride_divisor: u64) -> bool {
    stride_mode == COHORT_STRIDE_IDENTITY
        || ((stride_mode == COHORT_STRIDE_ROW || stride_mode == COHORT_STRIDE_COLUMN)
            && stride_divisor != 0_u64)
}

#[cube]
fn cohort_for_element(
    element: usize,
    base_cohort: u64,
    stride_mode: u32,
    stride_divisor: u64,
) -> usize {
    let index = u64::cast_from(element);
    let mut offset = 0_u64;
    if stride_mode == COHORT_STRIDE_IDENTITY {
        offset = index;
    } else if stride_mode == COHORT_STRIDE_ROW {
        offset = index / stride_divisor;
    } else if stride_mode == COHORT_STRIDE_COLUMN {
        offset = index % stride_divisor;
    } else {
        terminate!();
    }
    usize::cast_from(base_cohort + offset)
}

#[cube]
pub(crate) fn nonfinite(value: f32) -> bool {
    IsNan::is_nan(value) || IsInf::is_inf(value)
}

#[cube]
pub(crate) fn invalid_age_product(value: f32) -> bool {
    nonfinite(value)
        || value < 0.0_f32
        || value > 1.0_f32
        || u32::reinterpret(value) == BINARY32_SIGN_BIT
}

#[cube]
fn advanced_product(current: f32, beta: f32, active: u8) -> f32 {
    if active == 0_u8 {
        current
    } else {
        current * beta
    }
}

#[cube]
fn validate_step_inputs(
    parameter: f32,
    gradient: f32,
    first_moment: f32,
    second_moment: f32,
) -> u64 {
    if nonfinite(parameter)
        || nonfinite(gradient)
        || nonfinite(first_moment)
        || nonfinite(second_moment)
    {
        STATUS_NONFINITE
    } else if second_moment < 0.0_f32 {
        STATUS_INVALID_DOMAIN
    } else {
        STATUS_OK
    }
}

#[cube]
fn invalid_advanced_products(first_beta_product: f32, second_beta_product: f32) -> bool {
    invalid_advanced_product(first_beta_product) || invalid_advanced_product(second_beta_product)
}

#[cube]
fn invalid_advanced_product(value: f32) -> bool {
    nonfinite(value)
        || value < 0.0_f32
        || value >= 1.0_f32
        || u32::reinterpret(value) == BINARY32_SIGN_BIT
}

#[cube]
fn invalid_updated_values(parameter: f32, first_moment: f32, second_moment: f32) -> bool {
    nonfinite(parameter)
        || nonfinite(first_moment)
        || nonfinite(second_moment)
        || second_moment < 0.0_f32
}

#[cube]
fn invalid_decoded_moments(first_moment: f32, second_moment: f32) -> bool {
    nonfinite(first_moment) || nonfinite(second_moment) || second_moment < 0.0_f32
}

#[cube]
fn next_first_moment(current: f32, gradient: f32, beta: f32) -> f32 {
    // OPT-STATE-001: first' = beta * first + (1 - beta) * gradient.
    let decay = beta * current;
    let innovation = (1.0_f32 - beta) * gradient;
    decay + innovation
}

#[cube]
fn next_second_moment(current: f32, gradient: f32, beta: f32) -> f32 {
    // OPT-STATE-001: second' = beta * second + (1 - beta) * gradient^2.
    let decay = beta * current;
    let gradient_square = gradient * gradient;
    let innovation = (1.0_f32 - beta) * gradient_square;
    decay + innovation
}

#[cube]
fn next_master_parameter(
    current: f32,
    first_moment: f32,
    corrected_second: f32,
    first_beta_product: f32,
    learning_rate: f32,
    epsilon: f32,
    weight_decay: f32,
    apply_decay: u32,
) -> f32 {
    // OPT-STATE-001: decay the master parameter, then subtract the bias-corrected Adam delta.
    let corrected_first = first_moment / (1.0_f32 - first_beta_product);
    let direction = corrected_first / (corrected_second.sqrt() + epsilon);
    let decay_fraction = learning_rate * weight_decay;
    let decay_multiplier = if apply_decay == 0 {
        1.0_f32
    } else {
        1.0_f32 - decay_fraction
    };
    let decayed = current * decay_multiplier;
    decayed - learning_rate * direction
}

#[cube(launch)]
pub(crate) fn advance_ages_kernel(
    current_first: &Tensor<f32>,
    current_second: &Tensor<f32>,
    current_update_count: &Tensor<u64>,
    active_cohorts: &Tensor<u8>,
    next_first: &mut Tensor<f32>,
    next_second: &mut Tensor<f32>,
    next_update_count: &mut Tensor<u64>,
    status: &mut Tensor<u64>,
    beta_one: f32,
    beta_two: f32,
) {
    let cohort = ABSOLUTE_POS;
    if cohort >= current_first.len() {
        terminate!();
    }
    status[cohort] = STATUS_OK;
    if current_update_count[0] == UPDATE_COUNT_MAXIMUM {
        status[cohort] = STATUS_UPDATE_COUNT_EXHAUSTED;
        terminate!();
    }
    let first = current_first[cohort];
    let second = current_second[cohort];
    if invalid_age_product(first) || invalid_age_product(second) {
        status[cohort] = STATUS_INVALID_DOMAIN;
        terminate!();
    }
    let advanced_first = advanced_product(first, beta_one, active_cohorts[cohort]);
    let advanced_second = advanced_product(second, beta_two, active_cohorts[cohort]);
    if nonfinite(advanced_first) || nonfinite(advanced_second) {
        status[cohort] = STATUS_NONFINITE;
        terminate!();
    }
    next_first[cohort] = advanced_first;
    next_second[cohort] = advanced_second;
    if cohort == 0 {
        next_update_count[0] = current_update_count[0] + 1_u64;
    }
}

#[cube(launch)]
pub(crate) fn adamw32_step_kernel(
    parameter: &Tensor<f32>,
    gradient: &Tensor<f32>,
    current_first: &Tensor<f32>,
    current_second: &Tensor<f32>,
    active_cohorts: &Tensor<u8>,
    next_first_products: &Tensor<f32>,
    next_second_products: &Tensor<f32>,
    next_parameter: &mut Tensor<f32>,
    next_first: &mut Tensor<f32>,
    next_second: &mut Tensor<f32>,
    status: &mut Tensor<u64>,
    base_cohort: u64,
    stride_mode: u32,
    stride_divisor: u64,
    learning_rate: f32,
    beta_one: f32,
    beta_two: f32,
    epsilon: f32,
    weight_decay: f32,
    apply_decay: u32,
) {
    let element = ABSOLUTE_POS;
    if element >= parameter.len() {
        terminate!();
    }
    status[element] = STATUS_OK;
    if !is_valid_cohort_stride_mode(stride_mode, stride_divisor) {
        status[element] = STATUS_INVALID_DOMAIN;
        terminate!();
    }
    let current_parameter = parameter[element];
    let current_gradient = gradient[element];
    let first = current_first[element];
    let second = current_second[element];
    let input_status = validate_step_inputs(current_parameter, current_gradient, first, second);
    if input_status != STATUS_OK {
        status[element] = input_status;
        terminate!();
    }
    let cohort = cohort_for_element(element, base_cohort, stride_mode, stride_divisor);
    if active_cohorts[cohort] == 0_u8 {
        next_parameter[element] = current_parameter;
        next_first[element] = first;
        next_second[element] = second;
    } else {
        let first_product = next_first_products[cohort];
        let second_product = next_second_products[cohort];
        if invalid_advanced_products(first_product, second_product) {
            status[element] = STATUS_INVALID_DOMAIN;
            terminate!();
        }
        let updated_first = next_first_moment(first, current_gradient, beta_one);
        let updated_second = next_second_moment(second, current_gradient, beta_two);
        // OPT-STATE-001 denominator safety: infinity would silently erase the adaptive step.
        let corrected_second = updated_second / (1.0_f32 - second_product);
        if nonfinite(corrected_second) {
            status[element] = STATUS_NONFINITE;
            terminate!();
        }
        let updated_parameter = next_master_parameter(
            current_parameter,
            updated_first,
            corrected_second,
            first_product,
            learning_rate,
            epsilon,
            weight_decay,
            apply_decay,
        );
        if invalid_updated_values(updated_parameter, updated_first, updated_second) {
            status[element] = STATUS_NONFINITE;
            terminate!();
        }
        next_parameter[element] = updated_parameter;
        next_first[element] = updated_first;
        next_second[element] = updated_second;
    }
}

#[cube]
fn q8_block_stop(start: usize, element_count: usize) -> usize {
    if start + Q8_BLOCK_SIZE < element_count {
        start + Q8_BLOCK_SIZE
    } else {
        element_count
    }
}

#[cube]
fn invalid_q8_scale(scale: f32) -> bool {
    nonfinite(scale) || scale < 0.0_f32 || u32::reinterpret(scale) == BINARY32_SIGN_BIT
}

#[cube]
fn invalid_signed_block(codes: &Tensor<u8>, start: usize, stop: usize, scale: f32) -> bool {
    let mut endpoint_present = false;
    let mut zero_canonical = true;
    for element in start..stop {
        let code = codes[element];
        endpoint_present = endpoint_present || code == 0_u8 || code == 255_u8;
        zero_canonical = zero_canonical && code == 127_u8;
    }
    if scale == 0.0_f32 {
        !zero_canonical
    } else {
        !endpoint_present
    }
}

#[cube]
fn invalid_unsigned_block(codes: &Tensor<u8>, start: usize, stop: usize, scale: f32) -> bool {
    let mut endpoint_present = false;
    let mut zero_canonical = true;
    for element in start..stop {
        let code = codes[element];
        endpoint_present = endpoint_present || code == 255_u8;
        zero_canonical = zero_canonical && code == 0_u8;
    }
    if scale == 0.0_f32 {
        !zero_canonical
    } else {
        !endpoint_present
    }
}

#[cube]
fn invalid_q8_block(
    first_codes: &Tensor<u8>,
    second_codes: &Tensor<u8>,
    start: usize,
    stop: usize,
    first_scale: f32,
    second_scale: f32,
) -> bool {
    invalid_q8_scale(first_scale)
        || invalid_q8_scale(second_scale)
        || invalid_signed_block(first_codes, start, stop, first_scale)
        || invalid_unsigned_block(second_codes, start, stop, second_scale)
}

#[derive(CubeLaunch, CubeType)]
pub(crate) struct Q8StateInput {
    pub(crate) first_codes: OwnedTensor<u8>,
    pub(crate) first_scales: OwnedTensor<f32>,
    pub(crate) second_codes: OwnedTensor<u8>,
    pub(crate) second_scales: OwnedTensor<f32>,
    pub(crate) signed_codebook: OwnedTensor<f32>,
    pub(crate) unsigned_codebook: OwnedTensor<f32>,
}

#[cube(launch)]
pub(crate) fn q8_decode_kernel(
    state: &Q8StateInput,
    active_cohorts: &Tensor<u8>,
    decoded_first: &mut Tensor<f32>,
    decoded_second: &mut Tensor<f32>,
    changed_blocks: &mut Tensor<u8>,
    status: &mut Tensor<u64>,
    base_cohort: u64,
    stride_mode: u32,
    stride_divisor: u64,
) {
    let block = ABSOLUTE_POS;
    if block >= state.first_scales.len() {
        terminate!();
    }
    status[block] = STATUS_OK;
    changed_blocks[block] = 0_u8;
    if !is_valid_cohort_stride_mode(stride_mode, stride_divisor) {
        status[block] = STATUS_INVALID_DOMAIN;
        terminate!();
    }
    let start = block * Q8_BLOCK_SIZE;
    let stop = q8_block_stop(start, decoded_first.len());
    let first_scale = state.first_scales[block];
    let second_scale = state.second_scales[block];
    if invalid_q8_block(
        &state.first_codes,
        &state.second_codes,
        start,
        stop,
        first_scale,
        second_scale,
    ) {
        status[block] = STATUS_INVALID_DOMAIN;
        terminate!();
    }
    for element in start..stop {
        let first_moment =
            first_scale * state.signed_codebook[usize::cast_from(state.first_codes[element])];
        let second_moment =
            second_scale * state.unsigned_codebook[usize::cast_from(state.second_codes[element])];
        if invalid_decoded_moments(first_moment, second_moment) {
            status[block] = STATUS_NONFINITE;
            terminate!();
        }
        decoded_first[element] = first_moment;
        decoded_second[element] = second_moment;
        let cohort = cohort_for_element(element, base_cohort, stride_mode, stride_divisor);
        if active_cohorts[cohort] != 0_u8 {
            changed_blocks[block] = 1_u8;
        }
    }
}

#[cube(launch)]
pub(crate) fn q8_encode_kernel(
    logical_first: &Tensor<f32>,
    logical_second: &Tensor<f32>,
    state: &Q8StateInput,
    changed_blocks: &Tensor<u8>,
    next_first_codes: &mut Tensor<u8>,
    next_first_scales: &mut Tensor<f32>,
    next_second_codes: &mut Tensor<u8>,
    next_second_scales: &mut Tensor<f32>,
) {
    let block = ABSOLUTE_POS;
    if block >= state.first_scales.len() {
        terminate!();
    }
    let start = block * Q8_BLOCK_SIZE;
    let stop = q8_block_stop(start, logical_first.len());
    if changed_blocks[block] == 0_u8 {
        next_first_scales[block] = state.first_scales[block];
        next_second_scales[block] = state.second_scales[block];
        for element in start..stop {
            next_first_codes[element] = state.first_codes[element];
            next_second_codes[element] = state.second_codes[element];
        }
    } else {
        let first_scale = maximum_magnitude(logical_first, start, stop);
        let second_scale = maximum_value(logical_second, start, stop);
        next_first_scales[block] = first_scale;
        next_second_scales[block] = second_scale;
        for element in start..stop {
            next_first_codes[element] =
                encode_signed(logical_first[element], first_scale, &state.signed_codebook);
            next_second_codes[element] = encode_unsigned(
                logical_second[element],
                second_scale,
                &state.unsigned_codebook,
            );
        }
    }
}

#[cube]
fn maximum_magnitude(values: &Tensor<f32>, start: usize, stop: usize) -> f32 {
    let mut maximum = 0.0_f32;
    for element in start..stop {
        let value = values[element];
        let magnitude = if value < 0.0_f32 { -value } else { value };
        maximum = if magnitude > maximum {
            magnitude
        } else {
            maximum
        };
    }
    maximum
}

#[cube]
fn maximum_value(values: &Tensor<f32>, start: usize, stop: usize) -> f32 {
    let mut maximum = 0.0_f32;
    for element in start..stop {
        let value = values[element];
        maximum = if value > maximum { value } else { maximum };
    }
    maximum
}
