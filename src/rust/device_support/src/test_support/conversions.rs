//! Shared test-only dtype-finiteness contract assertions for Burn and CubeCL.

use std::error::Error;
use std::fmt::Debug;

use kamerton_contracts::v1::{ElementDataType, TensorShape};

use crate::dtype_conversion::{DTypeConversionSource, DTypeConversionValues};

/// Converts a slice of `f32` values into their exact IEEE-754 bit patterns.
#[must_use]
pub fn fp32_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Converts a slice of engine `bf16` values into their exact 16-bit representations.
#[must_use]
pub fn bf16_bits<Bf16: Copy>(values: &[Bf16], to_bits: fn(Bf16) -> u16) -> Vec<u16> {
    values.iter().copied().map(to_bits).collect()
}

/// Borrows binary32 values from a test dtype-conversion result, or `None` for bfloat16.
#[must_use]
pub fn dtype_values_binary32<Bf16>(values: &DTypeConversionValues<Bf16>) -> Option<&[f32]> {
    match values {
        DTypeConversionValues::Binary32(slice) => Some(slice),
        DTypeConversionValues::BFloat16(_slice) => None,
    }
}

/// Borrows bfloat16 values from a test dtype-conversion result, or `None` for binary32.
#[must_use]
pub fn dtype_values_bfloat16<Bf16>(values: &DTypeConversionValues<Bf16>) -> Option<&[Bf16]> {
    match values {
        DTypeConversionValues::BFloat16(slice) => Some(slice),
        DTypeConversionValues::Binary32(_slice) => None,
    }
}

/// Verifies that a dtype-finiteness validator accepts signed zero, minimum subnormals, and
/// maximum finite values in both binary32 and bfloat16 sources without altering retained bits.
pub fn assert_dtype_source_accepts_finite_edges<Bf16, E>(
    validate: impl Fn(DTypeConversionSource<'_, Bf16>) -> Result<(), E>,
    bf16_from_bits: impl Fn(u16) -> Bf16,
    bf16_to_bits: impl Fn(Bf16) -> u16,
) where
    Bf16: Copy,
    E: Debug + PartialEq,
{
    let binary32 = [
        f32::from_bits(0x8000_0000),
        f32::from_bits(0x0000_0001),
        f32::MAX,
    ];
    let bfloat16 = [
        bf16_from_bits(0x8000),
        bf16_from_bits(0x0001),
        bf16_from_bits(0x7F7F),
    ];
    let observed = (
        validate(DTypeConversionSource::Binary32(&binary32)),
        validate(DTypeConversionSource::BFloat16(&bfloat16)),
    );
    assert_eq!(observed, (Ok(()), Ok(())));
    assert_eq!(
        binary32.map(f32::to_bits),
        [0x8000_0000, 0x0000_0001, 0x7F7F_FFFF]
    );
    assert_eq!(bfloat16.map(bf16_to_bits), [0x8000, 0x0001, 0x7F7F]);
}

/// Verifies that a dtype-finiteness validator rejects the first nonfinite index in both binary32
/// and bfloat16 sources.
pub fn assert_dtype_source_refuses_first_nonfinite<Bf16, E>(
    validate: impl Fn(DTypeConversionSource<'_, Bf16>) -> Result<(), E>,
    bf16_from_f32: impl Fn(f32) -> Bf16,
    bf16_from_bits: impl Fn(u16) -> Bf16,
    expected: E,
) where
    E: Clone + Debug + PartialEq,
{
    let binary32 = [1.0_f32, f32::INFINITY, f32::NAN];
    let bfloat16 = [
        bf16_from_f32(1.0),
        bf16_from_bits(0xFF80),
        bf16_from_bits(0x7FC1),
    ];
    let observed = (
        validate(DTypeConversionSource::Binary32(&binary32)),
        validate(DTypeConversionSource::BFloat16(&bfloat16)),
    );
    assert_eq!(observed, (Err(expected.clone()), Err(expected)));
}

/// Verifies a dtype-conversion host-request constructor refuses a single-element bfloat16 sample
/// targeting `destination` with the exact `expected` engine error.
///
/// # Errors
///
/// Returns an error if test shape construction fails.
pub fn assert_dtype_route_refused<Bf16, E>(
    bf16_from_bits: fn(u16) -> Bf16,
    sample_bits: u16,
    destination: ElementDataType,
    build: impl FnOnce(&TensorShape, &[Bf16], ElementDataType) -> Result<(), E>,
    expected: E,
) -> Result<(), Box<dyn Error>>
where
    E: Debug + PartialEq,
{
    let shape = TensorShape::new(&[1])?;
    let source = [bf16_from_bits(sample_bits)];
    assert_eq!(build(&shape, &source, destination), Err(expected));
    Ok(())
}

#[cfg(test)]
mod when_typed_output_is_borrowed_tests {
    use super::*;

    #[test]
    fn should_refuse_wrong_storage_even_when_the_result_is_empty() {
        // Given: empty outputs still have distinct storage types.
        let binary = DTypeConversionValues::<u16>::Binary32(vec![]);
        let brain = DTypeConversionValues::BFloat16(vec![0x8000_u16]);
        // When: both typed views are requested from each result.
        let binary_views = (
            dtype_values_binary32(&binary),
            dtype_values_bfloat16(&binary),
        );
        let brain_views = (dtype_values_binary32(&brain), dtype_values_bfloat16(&brain));
        // Then: absence of a matching type is distinct from an empty borrowed slice.
        assert_eq!(binary_views, (Some([].as_slice()), None));
        assert_eq!(brain_views, (None, Some([0x8000].as_slice())));
    }
}
