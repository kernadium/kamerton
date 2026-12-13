//! Pure finite Marsaglia word-pair conversion for PRNG-001 parameter initialization.

use super::{NormalMath, RandomInputError, uniform_fraction};

/// Converts one explicit Philox word pair into the first Marsaglia-polar component.
///
/// Returns `None` when the pair lies outside the open unit disk, allowing the engine-owned
/// address scheduler to try its next finite candidate. This leaf owns no stream selection,
/// addressing, traversal, storage, or retry policy.
///
/// # Errors
///
/// Returns a typed strict-scalar refusal from the supplied identified math provider.
pub fn convert_normal_word_pair<Math: NormalMath + ?Sized>(
    first_word: u32,
    second_word: u32,
    normal_math: &mut Math,
) -> Result<Option<f32>, RandomInputError> {
    let first_uniform = uniform_fraction(first_word);
    let second_uniform = uniform_fraction(second_word);
    let scaled_first = multiply_binary32(2.0, first_uniform);
    let scaled_second = multiply_binary32(2.0, second_uniform);
    let first_coordinate = subtract_binary32(scaled_first, 1.0);
    let second_coordinate = subtract_binary32(scaled_second, 1.0);
    let first_squared = multiply_binary32(first_coordinate, first_coordinate);
    let second_squared = multiply_binary32(second_coordinate, second_coordinate);
    let radius_squared = add_binary32(first_squared, second_squared);
    if radius_squared <= 0.0 || radius_squared >= 1.0 {
        return Ok(None);
    }

    let log_radius = normal_math.log32(radius_squared)?;
    let numerator = multiply_binary32(-2.0, log_radius);
    let quotient = normal_math.divide32(numerator, radius_squared)?;
    let multiplier = normal_math.square_root32(quotient)?;
    Ok(Some(multiply_binary32(first_coordinate, multiplier)))
}

#[inline(never)]
fn multiply_binary32(left: f32, right: f32) -> f32 {
    left * right
}

#[inline(never)]
fn subtract_binary32(left: f32, right: f32) -> f32 {
    left - right
}

#[inline(never)]
fn add_binary32(left: f32, right: f32) -> f32 {
    left + right
}
