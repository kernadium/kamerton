//! PRNG-001 explicit neuron reset: the decision's address KATs and the golden reset slices.

use std::error::Error;

use kamerton_contracts::v1::optimizer_reset_slice_sha256;
use kamerton_determinism::RandomInputError;

use super::materialize_neuron_reset_weights;
use super::random::neuron_reset_address;
use super::test_support::configuration;

#[test]
fn should_match_the_decision_address_kats_when_neuron_reset_streams_are_addressed()
-> Result<(), Box<dyn Error>> {
    // Given: PRNG-001 explicit_neuron_reset.address_kats: the small
    // slice (block 0, intermediate 1, width 2, intermediate width 3), its second generation and
    // later attempts, the maximum boundary, and the next-generation refusal; and rust_cubecl's refusals
    // just outside each other bound of the domain (ordinal, generation, element, attempt).

    // When: each address is derived.
    let up = neuron_reset_address(1, 1, 2, 0)?;
    let gate = neuron_reset_address(2, 1, 3, 0)?;
    let down = neuron_reset_address(3, 1, 4, 0)?;
    let attempt_one = neuron_reset_address(1, 1, 2, 1)?;
    let attempt_two = neuron_reset_address(1, 1, 2, 2)?;
    let second_generation = neuron_reset_address(1, 2, 2, 0)?;
    let maximum = neuron_reset_address(300_000_000, 30_023_997, 4_611_686_014_132_420_608, 255)?;
    let refused = neuron_reset_address(300_000_000, 30_023_998, 0, 0);
    let outside = [
        neuron_reset_address(0, 1, 0, 0),
        neuron_reset_address(300_000_001, 1, 0, 0),
        neuron_reset_address(1, 0, 0, 0),
        neuron_reset_address(1, 1, 4_611_686_014_132_420_609, 0),
        neuron_reset_address(1, 1, 0, 256),
    ];

    // Then: every stream, block counter and lane pair equals the decision's values.
    let summary = |address: super::random::NormalAddress| {
        (
            address.stream_id,
            address.block_counter,
            address.first_lane,
            address.second_lane,
        )
    };
    assert_eq!(summary(up), (0x4000_0000_0000_0080, 2, 0, 1));
    assert_eq!(summary(gate), (0x4000_0000_0000_0100, 3, 0, 1));
    assert_eq!(summary(down), (0x4000_0000_0000_0180, 4, 0, 1));
    assert_eq!(summary(attempt_one), (0x4000_0000_0000_0080, 2, 2, 3));
    assert_eq!(summary(attempt_two), (0x4000_0000_0000_0081, 2, 0, 1));
    assert_eq!(summary(second_generation), (0x4000_0008_F0D1_8180, 2, 0, 1));
    assert_eq!(
        summary(maximum),
        (0x4FFF_FFFD_2D8C_BC7F, 4_611_686_014_132_420_608, 2, 3)
    );
    assert_eq!(refused, Err(RandomInputError::NormalStreamOutOfRange));
    assert_eq!(
        outside.map(|address| address.err()),
        [
            Some(RandomInputError::RandomMatrixOrdinalOutOfRange),
            Some(RandomInputError::RandomMatrixOrdinalOutOfRange),
            Some(RandomInputError::NormalStreamOutOfRange),
            Some(RandomInputError::NormalAddressArithmeticOverflow),
            Some(RandomInputError::SamplerAttemptOutOfRange),
        ]
    );
    Ok(())
}

#[test]
fn should_reproduce_the_golden_slices_when_the_golden_cohort_is_reset() -> Result<(), Box<dyn Error>>
{
    // Given: the golden four-apply model shape and seed, and the golden reset cohort (block 1,
    // intermediate 169, first neuron reset), whose slice digests every golden neuron reset event
    // records for that model and coordinate.
    let configuration = configuration(64, 64, 170, 2, 64, false)?;

    // When: the cohort's weights are materialized.
    let weights =
        materialize_neuron_reset_weights(configuration.model_configuration(), 0x123, (1, 169), 1)?;

    // Then: each slice matches the current canonical fp32 material and neuron-reset-slice/v1 domain.
    assert_eq!(
        optimizer_reset_slice_sha256("blocks.00000001.up_projection.weight", weights.up_row()),
        "8b8bb0776eab884a57bd2ed86d755e6b4e76424d3c3b2a50ac78da1b945c9fa9"
    );
    assert_eq!(
        optimizer_reset_slice_sha256("blocks.00000001.gate_projection.weight", weights.gate_row()),
        "14d3e33ff77f052c132e695c79116a96856305fb93efa3ab4f7e061c71872fbf"
    );
    assert_eq!(
        optimizer_reset_slice_sha256(
            "blocks.00000001.down_projection.weight",
            weights.down_column()
        ),
        "3b1f0d7c0342e3e1ee30db895ce2f1de80875728da616645902e81e9ab402aee"
    );
    Ok(())
}
