//! Complete actual battery-v1 readback through the unchanged strict scalar operations.

use super::*;
/// Protocol-free actual scalar operation readback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StrictScalarWitnessResult {
    /// Expected scalar result encoded in the low binary32 bits or full binary64 bits.
    pub expected_bits: u64,
    /// Actual executed scalar result with the same width convention.
    pub observed_bits: u64,
}

impl StrictScalarWitnessResult {
    /// Constructs one protocol-free expected/observed numerical pair.
    pub const fn new(expected_bits: u64, observed_bits: u64) -> Self {
        Self {
            expected_bits,
            observed_bits,
        }
    }
}

/// Complete immutable numerical observations; no fixture, hashing, or wire metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StrictScalarAssessment {
    witnesses: [StrictScalarWitnessResult; 25],
}

impl StrictScalarAssessment {
    /// Retains the complete fixed-order scalar readback.
    pub const fn new(witnesses: [StrictScalarWitnessResult; 25]) -> Self {
        Self { witnesses }
    }

    /// Returns the pure numerical admission decision over the captured readback.
    pub fn supported(&self) -> bool {
        self.witnesses
            .iter()
            .all(|row| row.expected_bits == row.observed_bits)
    }

    /// Returns all twenty-five original observations in frozen battery order.
    pub const fn witnesses(&self) -> &[StrictScalarWitnessResult; 25] {
        &self.witnesses
    }
}

pub(super) fn execute() -> Result<StrictScalarAssessment, RandomInputError> {
    let rows = environment().into_iter().chain(division_and_square_root());
    let mut observations: Vec<_> = rows.collect();
    for (input, expected) in FINITE_LOGARITHM_ROWS {
        observations.push(binary32(
            expected,
            logarithm(f32::from_bits(std::hint::black_box(input)))?,
        ));
    }
    let witnesses = observations
        .try_into()
        .map_err(|_| RandomInputError::StrictScalarSemanticsUnsupported)?;
    Ok(StrictScalarAssessment::new(witnesses))
}

fn environment() -> [StrictScalarWitnessResult; 8] {
    // Keep these fixed witness operands opaque to constant folding, not to runtime execution.
    let large = f64::from_bits(std::hint::black_box(0x4340_0000_0000_0000));
    let left = f64::from_bits(std::hint::black_box(0x3FF0_0000_0200_0000));
    let right = f64::from_bits(std::hint::black_box(0x3FEF_FFFF_FC00_0000));
    let half = f32::from_bits(std::hint::black_box(0x3380_0000));
    let first = f32::from_bits(std::hint::black_box(0x3E72_7F24));
    let second = f32::from_bits(std::hint::black_box(0x3CCB_B16D));
    [
        binary64(0, add_then_subtract_f64(large, 1.0)),
        binary32(0, add_then_subtract_f32(1.0, half)),
        binary64(0, multiply_then_add(left, right, -1.0)),
        binary64(0xBC90_0000_0000_0000, left.mul_add(right, -1.0)),
        binary32(0x3D68_3CEA, square_then_add(first, second)),
        binary32(0x3D68_3CEB, first.mul_add(first, second * second)),
        binary32(0x3F80_0000, add_f32(1.0, half)),
        binary32(0x3F80_0002, add_f32(f32::from_bits(0x3F80_0001), half)),
    ]
}

fn division_and_square_root() -> [StrictScalarWitnessResult; 5] {
    [
        binary32(0x3EAA_AAAB, divide(1.0, 3.0)),
        binary32(0, divide(f32::from_bits(1), 2.0)),
        binary32(2, divide(f32::from_bits(3), 2.0)),
        binary32(0x1A35_04F3, square_root(f32::from_bits(1))),
        binary32(0x3F7F_FFFF, square_root(f32::from_bits(0x3F7F_FFFF))),
    ]
}

fn binary32(expected: u32, actual: f32) -> StrictScalarWitnessResult {
    StrictScalarWitnessResult::new(u64::from(expected), u64::from(actual.to_bits()))
}

fn binary64(expected: u64, actual: f64) -> StrictScalarWitnessResult {
    StrictScalarWitnessResult::new(expected, actual.to_bits())
}
