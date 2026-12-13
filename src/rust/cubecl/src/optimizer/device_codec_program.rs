//! Canonical blockwise-q8 device-code selection helpers.
//!
//! These mirror the shared `kamerton_dtypes` leaf: 127 is the
//! sole signed zero code for both input zero signs, and nearest-code ties keep the lower code.
//! Unsigned code zero is positive at scale one; zero-block decisions use the scale alone.

use cubecl::prelude::*;

#[cube]
pub(super) fn encode_signed(value: f32, scale: f32, codebook: &Tensor<f32>) -> u8 {
    let bits = u32::reinterpret(value);
    if scale == 0.0_f32 || bits & 2_147_483_647_u32 == 0_u32 {
        127_u8
    } else {
        nearest_code(value / scale, codebook)
    }
}

#[cube]
pub(super) fn encode_unsigned(value: f32, scale: f32, codebook: &Tensor<f32>) -> u8 {
    if scale == 0.0_f32 {
        0_u8
    } else {
        nearest_code(value / scale, codebook)
    }
}

#[cube]
fn nearest_code(value: f32, codebook: &Tensor<f32>) -> u8 {
    let normalized = f64::cast_from(value);
    let mut nearest = 0_usize;
    let first_difference = f64::cast_from(codebook[0]) - normalized;
    let mut nearest_distance = if first_difference < 0.0_f64 {
        -first_difference
    } else {
        first_difference
    };
    for code in 1..256 {
        let difference = f64::cast_from(codebook[code]) - normalized;
        let distance = if difference < 0.0_f64 {
            -difference
        } else {
            difference
        };
        if distance < nearest_distance {
            nearest = code;
            nearest_distance = distance;
        }
    }
    u8::cast_from(nearest)
}
