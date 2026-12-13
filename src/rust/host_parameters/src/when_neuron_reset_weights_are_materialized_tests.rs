//! Selected reset slice KATs using the unchanged strict sampler and H_FANIN/D1 scales.

use super::{ParameterInitializationError, materialize_neuron_reset_weights};
use crate::random_number_generation::RandomInputError;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::first_generation(1, [0x3fb05fa7,0xbf1df7de,0xbf829557,0xbe9995cc,0x3d6a292b,0xbcf858b9])]
#[case::second_generation(2, [0xbf4cdad7,0xbe172193,0xbf979186,0x3ec50a0f,0xba091a2c,0x3eae0184])]
fn should_match_retained_slice_bits_when_seed_role_element_and_generation_are_exact(
    #[case] generation: u32,
    #[case] expected: [u32; 6],
) -> Result<(), Box<dyn Error>> {
    // Given: asymmetric two-block model and independently retained canonical PRNG-001 slice observations.
    // Observations and source/command identities are retained in build/rust_educational-reset/RESULTS.md.
    let model = crate::test_support::model_configuration(2, 2, 3, 2, 2, true)?;
    // When: the engine materializes only block 1 intermediate 1 with the unchanged root seed.
    let material = materialize_neuron_reset_weights(&model, 0x123, 1, 1, generation)?;
    // Then: all row/column values match exactly, including the down-projection depth scale.
    let actual = material
        .up_row()
        .iter()
        .chain(material.gate_row())
        .chain(material.down_column())
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
    Ok(())
}

#[rstest]
#[case::block(2, 1, 1, ParameterInitializationError::PlanMismatch)]
#[case::intermediate(1, 3, 1, ParameterInitializationError::PlanMismatch)]
#[case::generation_zero(
    1,
    1,
    0,
    ParameterInitializationError::Random(RandomInputError::NeuronResetCoordinateOutOfRange)
)]
#[case::generation_exhausted(
    1,
    1,
    30_023_998,
    ParameterInitializationError::Random(RandomInputError::NeuronResetCoordinateOutOfRange)
)]
fn should_return_no_material_when_reset_coordinate_is_outside_its_model_or_generation(
    #[case] block: u64,
    #[case] intermediate: u64,
    #[case] generation: u32,
    #[case] expected: ParameterInitializationError,
) -> Result<(), Box<dyn Error>> {
    // Given: one adjacent coordinate outside the authenticated model or complete reset domain.
    let model = crate::test_support::model_configuration(2, 2, 3, 2, 2, true)?;
    // When: materialization validates bounds before any sampler or destination allocation.
    let observed = materialize_neuron_reset_weights(&model, 0x123, block, intermediate, generation);
    // Then: no partial slice is returned and the precise coordinate refusal remains visible.
    assert_eq!(observed.err(), Some(expected));
    Ok(())
}
