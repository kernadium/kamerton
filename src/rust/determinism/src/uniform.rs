//! Exact PRNG-001 full24 closed-open binary32 conversion.

const UNIFORM_DISCARD_BIT_COUNT: u32 = 8;
const UNIFORM_SCALE: f32 = f32::from_bits(0x3380_0000);

/// Converts one Philox word to the exact full24 binary32 value in `[0, 1)`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "the discarded low byte leaves an exactly representable unsigned 24-bit integer"
)]
pub fn uniform_fraction(word: u32) -> f32 {
    ((word >> UNIFORM_DISCARD_BIT_COUNT) as f32) * UNIFORM_SCALE
}
