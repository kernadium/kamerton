//! Exact approved PRNG-001 explicit reset address KATs and adjacent domain refusals.

use super::{RandomInputError, neuron_reset_address};
use rstest::rstest;

#[rstest]
#[case::up(1, 1, 2, 0, 0x4000_0000_0000_0080, 0)]
#[case::gate(2, 1, 3, 0, 0x4000_0000_0000_0100, 0)]
#[case::down(3, 1, 4, 0, 0x4000_0000_0000_0180, 0)]
#[case::odd_attempt(1, 1, 2, 1, 0x4000_0000_0000_0080, 2)]
#[case::next_stream(1, 1, 2, 2, 0x4000_0000_0000_0081, 0)]
#[case::second_generation(1, 2, 2, 0, 0x4000_0008_F0D1_8180, 0)]
#[case::maximum(
    300_000_000,
    30_023_997,
    4_611_686_014_132_420_608,
    255,
    0x4FFF_FFFD_2D8C_BC7F,
    2
)]
fn should_match_frozen_tuple_when_reset_address_is_within_complete_domain(
    #[case] matrix: u64,
    #[case] generation: u32,
    #[case] element: u64,
    #[case] attempt: u32,
    #[case] stream: u64,
    #[case] lane: u8,
) -> Result<(), RandomInputError> {
    // Given: one approved small-slice, attempt-parity, next-generation or maximum-boundary coordinate.
    // When: the exact reset stream/counter/lanes are derived without allocation or seed transformation.
    let address = neuron_reset_address(matrix, generation, element, attempt)?;
    // Then: every tuple component agrees with the PRNG-001 known answer.
    assert_eq!(address.stream_id(), stream);
    assert_eq!(address.block_counter(), element);
    assert_eq!(address.first_lane(), lane);
    assert_eq!(address.second_lane(), lane + 1);
    Ok(())
}

#[rstest]
#[case::zero_generation(1, 0, 0, 0, RandomInputError::NeuronResetCoordinateOutOfRange)]
#[case::exhausted_generation(
    1,
    30_023_998,
    0,
    0,
    RandomInputError::NeuronResetCoordinateOutOfRange
)]
#[case::initial_input_matrix(0, 1, 0, 0, RandomInputError::RandomMatrixOrdinalOutOfRange)]
#[case::past_matrix(300_000_001, 1, 0, 0, RandomInputError::RandomMatrixOrdinalOutOfRange)]
#[case::past_element(
    1,
    1,
    4_611_686_014_132_420_609,
    0,
    RandomInputError::NeuronResetCoordinateOutOfRange
)]
#[case::past_attempt(1, 1, 0, 256, RandomInputError::SamplerAttemptOutOfRange)]
fn should_refuse_before_sampling_when_reset_coordinate_is_outside_complete_domain(
    #[case] matrix: u64,
    #[case] generation: u32,
    #[case] element: u64,
    #[case] attempt: u32,
    #[case] expected: RandomInputError,
) {
    // Given: one coordinate immediately beyond an independent closed reset domain.
    // When: reset address admission checks the complete coordinate.
    let observed = neuron_reset_address(matrix, generation, element, attempt);
    // Then: no partial-generation tail or adjacent initialization matrix is accepted.
    assert_eq!(observed, Err(expected));
}
