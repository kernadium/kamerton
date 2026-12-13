//! Initializer parameter traversal and scalar known-answer behavior.

use std::error::Error;

use kamerton_determinism::test_support::CountingUnitMath;

use super::{initialize_parameters, initialize_parameters_with_math};
use crate::configuration::{ConfigurationError, ModelConfiguration};
use crate::random_number_generation::RandomInputError;
use crate::test_support::model_configuration;
use crate::{ParameterInitializationError, ParameterRegistry};

fn tiny(output_bias: bool) -> Result<ModelConfiguration, ConfigurationError> {
    model_configuration(1, 1, 1, 1, 1, output_bias)
}

fn bits(registry: &ParameterRegistry, name: &str) -> Vec<u32> {
    registry
        .get(name)
        .map(|entry| entry.values().iter().map(|value| value.to_bits()).collect())
        .unwrap_or_default()
}

#[test]
fn should_publish_pinned_tiny_registry_when_injected_math_is_deterministic()
-> Result<(), Box<dyn Error>> {
    // Given: a tiny biased configuration and deterministic normal math.
    let configuration = tiny(true)?;
    let mut math = CountingUnitMath::unlimited();

    // When: the complete generation is initialized atomically.
    let registry = initialize_parameters_with_math(&configuration, 0, &mut math)?;

    // Then: order, parameter bits, identity, and calls match retained KATs.
    assert_eq!(
        registry
            .entries()
            .iter()
            .map(|entry| entry.canonical_name())
            .collect::<Vec<_>>(),
        [
            "input_projection.weight",
            "blocks.00000000.normalization_scale",
            "blocks.00000000.up_projection.weight",
            "blocks.00000000.gate_projection.weight",
            "blocks.00000000.down_projection.weight",
            "final_normalization.normalization_scale",
            "output_projection.weight",
            "output_projection.bias",
        ]
    );
    assert_eq!(bits(&registry, "input_projection.weight"), [0xBEC6_CE34]);
    assert_eq!(
        bits(&registry, "blocks.00000000.up_projection.weight"),
        [0xBF3D_F13A]
    );
    assert_eq!(
        bits(&registry, "blocks.00000000.gate_projection.weight"),
        [0x3F24_E880]
    );
    assert_eq!(
        bits(&registry, "blocks.00000000.down_projection.weight"),
        [0xBE70_8D10]
    );
    assert_eq!(bits(&registry, "output_projection.weight"), [0x3ECC_A7FC]);
    assert_eq!(
        bits(&registry, "blocks.00000000.normalization_scale"),
        [0x3F80_0000]
    );
    assert_eq!(
        bits(&registry, "final_normalization.normalization_scale"),
        [0x3F80_0000]
    );
    assert_eq!(bits(&registry, "output_projection.bias"), [0]);
    assert_eq!(
        registry.generation_id(),
        "2606281d7fac501d174238f22785c78b46f0f4f8ef8c24a4dd1e636c40f91076"
    );
    assert_eq!(math.operation_count(), 15);
    Ok(())
}

#[test]
fn should_publish_canonical_bits_when_production_provider_is_admitted() -> Result<(), Box<dyn Error>>
{
    // Given: a tiny configuration and the production strict-math route.
    let configuration = tiny(true)?;

    // When: public initialization admits its provider and materializes the generation.
    let registry = initialize_parameters(&configuration, 0)?;

    // Then: matrices and byte generation identity match the canonical production KAT.
    assert_eq!(bits(&registry, "input_projection.weight"), [0xBE9E_2D6B]);
    assert_eq!(
        bits(&registry, "blocks.00000000.up_projection.weight"),
        [0xBF21_9F10]
    );
    assert_eq!(
        bits(&registry, "blocks.00000000.gate_projection.weight"),
        [0x3F98_6B26]
    );
    assert_eq!(
        bits(&registry, "blocks.00000000.down_projection.weight"),
        [0xBEAB_1EAB]
    );
    assert_eq!(bits(&registry, "output_projection.weight"), [0x3F7A_C237]);
    assert_eq!(
        registry.generation_id(),
        "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab"
    );
    Ok(())
}

#[test]
fn should_preserve_shared_bytes_when_output_bias_is_enabled() -> Result<(), Box<dyn Error>> {
    // Given: otherwise identical configurations with output bias off and on.
    let biasless_configuration = tiny(false)?;
    let biased_configuration = tiny(true)?;
    let mut first_math = CountingUnitMath::unlimited();
    let mut second_math = CountingUnitMath::unlimited();

    // When: both complete generations are independently initialized.
    let biasless = initialize_parameters_with_math(&biasless_configuration, 0, &mut first_math)?;
    let biased = initialize_parameters_with_math(&biased_configuration, 0, &mut second_math)?;

    // Then: all shared values remain bit-identical and added bias is positive zero.
    for entry in biasless.entries() {
        assert_eq!(
            bits(&biasless, entry.canonical_name()),
            bits(&biased, entry.canonical_name())
        );
    }
    assert_eq!(bits(&biased, "output_projection.bias"), [0]);
    assert_eq!(first_math.operation_count(), second_math.operation_count());
    Ok(())
}

#[test]
fn should_publish_pinned_row_major_bits_when_matrix_is_asymmetric() -> Result<(), Box<dyn Error>> {
    // Given: an asymmetric model with multi-row and multi-column matrices.
    let configuration = model_configuration(2, 3, 2, 1, 2, true)?;
    let mut math = CountingUnitMath::unlimited();

    // When: its complete generation is initialized.
    let registry = initialize_parameters_with_math(&configuration, 0, &mut math)?;

    // Then: row-major input bits and complete fingerprint match retained KATs.
    assert_eq!(
        bits(&registry, "input_projection.weight"),
        [
            0xBE8C_93A3,
            0xBF2A_6132,
            0x3EF4_9BA7,
            0x3F03_6D3A,
            0xBE4E_1778,
            0xBEC0_E04B,
        ]
    );
    assert_eq!(
        registry.generation_id(),
        "69d6d3cdf8c75a78b48bba2b5ab64ab6cd93a9bf436781f74af2ca1da8e1e886"
    );
    Ok(())
}

#[test]
fn should_publish_nothing_when_provider_fails_after_partial_materialization()
-> Result<(), Box<dyn Error>> {
    // Given: a provider that refuses after two accepted normal values.
    let configuration = tiny(true)?;
    let mut math = CountingUnitMath::fail_at_logarithm(3);
    let mut published = None;

    // When: initialization reaches the third logarithm operation.
    let result = initialize_parameters_with_math(&configuration, 0, &mut math);
    let observed_error = match result {
        Ok(registry) => {
            published = Some(registry);
            None
        }
        Err(error) => Some(error),
    };

    // Then: exact refusal escapes and no partial registry is publishable.
    assert_eq!(
        observed_error,
        Some(ParameterInitializationError::Random(
            RandomInputError::StrictScalarSemanticsUnsupported
        ))
    );
    assert!(published.is_none());
    assert_eq!(math.operation_count(), 7);
    assert_eq!(math.logarithm_count(), 3);
    Ok(())
}
