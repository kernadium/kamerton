//! Complete parameter-generation initialization tests.

use std::error::Error;

use burn::tensor::DType;
use kamerton_determinism::RandomInputError;
use kamerton_determinism::test_support::CountingUnitMath;

use super::initialization::{
    initialize_parameters_with_admitted_math, initialize_parameters_with_math,
};
use super::when_engine_initialization_is_exercised_tests::configuration_with_dimensions;
use super::{
    BurnParameterInitializationError, BurnParameterRegistry, BurnParameterRegistryEntry,
    InitializedBurnEngine, initialize,
};
use crate::graph_support::cpu_autodiff_device;

#[test]
fn should_publish_canonical_generation_when_host_model_is_initialized() -> Result<(), Box<dyn Error>>
{
    // Given: one authenticated tiny biased configuration and the admitted strict scalar provider.
    let configuration = configuration_with_dimensions(1, 1, 1, 1, 1, true)?;

    // When: rust_burn materializes and uploads every parameter before publishing the host owner.
    let engine = initialize(
        &configuration,
        &crate::test_support::initialization_input(0)?,
    )?;

    // Then: exact order, values, identity, and authenticated configuration match the retained KAT.
    assert_canonical_tiny_generation(engine.parameter_registry())?;
    assert_eq!(
        engine.model_configuration(),
        *configuration.model_configuration()
    );
    assert_eq!(
        engine.configuration_sha256(),
        configuration.configuration_sha256()
    );
    assert_eq!(
        engine.execution_configuration(),
        configuration.execution_configuration()
    );
    #[cfg(feature = "rocm")]
    assert_eq!(engine.runtime_route, super::BurnRuntimeRoute::HostFlex);
    Ok(())
}

#[test]
fn should_materialize_complete_inventory_when_output_bias_modes_differ()
-> Result<(), Box<dyn Error>> {
    // Given: two authenticated multi-block configurations differing only by output-head bias.
    let biasless_configuration = configuration_with_dimensions(2, 3, 4, 2, 2, false)?;
    let biased_configuration = configuration_with_dimensions(2, 3, 4, 2, 2, true)?;

    // When: both complete generations initialize through independent fresh Burn allocations.
    let biasless = initialize(
        &biasless_configuration,
        &crate::test_support::initialization_input(0)?,
    )?;
    let biased = initialize(
        &biased_configuration,
        &crate::test_support::initialization_input(0)?,
    )?;

    // Then: the complete 4*L+3(+bias) inventories, shapes, and shared bytes remain exact.
    assert_shared_inventory(&biasless, &biased)?;
    assert_output_bias_modes(&biasless, &biased)?;
    assert_ne!(
        biasless.parameter_generation_id(),
        biased.parameter_generation_id()
    );
    Ok(())
}

#[test]
fn should_match_row_major_generation_when_test_math_is_injected() -> Result<(), Box<dyn Error>> {
    // Given: an asymmetric full inventory and a deterministic scalar provider.
    let configuration = configuration_with_dimensions(2, 3, 2, 1, 2, true)?;
    let mut math = CountingUnitMath::unlimited();

    // When: the production traversal and upload boundary consume that provider.
    let registry = initialize_parameters_with_math(
        &cpu_autodiff_device(),
        configuration.model_configuration(),
        0,
        &mut math,
    )?;

    // Then: row-major words and the complete generation retain the established independent KAT.
    assert_eq!(
        bits(&registry, "input_projection.weight")?,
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
        registry.generation_id().as_str(),
        "69d6d3cdf8c75a78b48bba2b5ab64ab6cd93a9bf436781f74af2ca1da8e1e886"
    );
    assert_eq!(math.operation_count(), 90);
    Ok(())
}

#[test]
fn should_refuse_before_materialization_when_normal_provider_identity_is_wrong()
-> Result<(), Box<dyn Error>> {
    // Given: an otherwise valid provider whose identity is not the admitted strict implementation.
    let configuration = configuration_with_dimensions(1, 1, 1, 1, 1, true)?;
    let mut math = CountingUnitMath::unlimited();

    // When: the authenticated initialization boundary checks the provider.
    let observed = initialize_parameters_with_admitted_math(
        &cpu_autodiff_device(),
        configuration.model_configuration(),
        0,
        &mut math,
    );

    // Then: it refuses before consuming random material or publishing a registry.
    assert!(matches!(
        observed,
        Err(BurnParameterInitializationError::Random(
            RandomInputError::StrictNormalMathProviderIdentityMismatch
        ))
    ));
    assert_eq!(math.operation_count(), 0);
    Ok(())
}

#[test]
fn should_publish_nothing_when_math_refuses_after_partial_materialization()
-> Result<(), Box<dyn Error>> {
    // Given: a provider that refuses after two accepted normal values.
    let configuration = configuration_with_dimensions(1, 1, 1, 1, 1, true)?;
    let mut math = CountingUnitMath::fail_at_logarithm(3);

    // When: private host materialization reaches the third logarithm operation.
    let observed = initialize_parameters_with_math(
        &cpu_autodiff_device(),
        configuration.model_configuration(),
        0,
        &mut math,
    );

    // Then: the exact refusal escapes and no complete registry is returned.
    assert!(matches!(
        observed,
        Err(BurnParameterInitializationError::Random(
            RandomInputError::StrictScalarSemanticsUnsupported
        ))
    ));
    assert_eq!(math.operation_count(), 7);
    assert_eq!(math.logarithm_count(), 3);
    Ok(())
}

fn assert_shared_inventory(
    biasless: &InitializedBurnEngine,
    biased: &InitializedBurnEngine,
) -> Result<(), Box<dyn Error>> {
    let expected = [
        ("input_projection.weight", &[3, 2][..]),
        ("blocks.00000000.normalization_scale", &[3][..]),
        ("blocks.00000000.up_projection.weight", &[4, 3][..]),
        ("blocks.00000000.gate_projection.weight", &[4, 3][..]),
        ("blocks.00000000.down_projection.weight", &[3, 4][..]),
        ("blocks.00000001.normalization_scale", &[3][..]),
        ("blocks.00000001.up_projection.weight", &[4, 3][..]),
        ("blocks.00000001.gate_projection.weight", &[4, 3][..]),
        ("blocks.00000001.down_projection.weight", &[3, 4][..]),
        ("final_normalization.normalization_scale", &[3][..]),
        ("output_projection.weight", &[2, 3][..]),
    ];
    assert_eq!(biasless.parameter_registry().len(), 11);
    assert_eq!(biased.parameter_registry().len(), 12);
    for (name, dimensions) in expected {
        let biasless_entry = biasless.parameter_registry().get(name);
        let biased_entry = biased.parameter_registry().get(name);
        assert_eq!(
            biasless_entry.map(BurnParameterRegistryEntry::shape),
            biased_entry.map(BurnParameterRegistryEntry::shape)
        );
        assert_eq!(
            biasless_entry.map(|entry| entry.shape().dimensions()),
            Some(dimensions)
        );
        assert_eq!(
            bits(biasless.parameter_registry(), name)?,
            bits(biased.parameter_registry(), name)?
        );
    }
    Ok(())
}

fn assert_output_bias_modes(
    biasless: &InitializedBurnEngine,
    biased: &InitializedBurnEngine,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        biased
            .parameter_registry()
            .get("output_projection.bias")
            .map(|entry| entry.shape().dimensions()),
        Some([2].as_slice())
    );
    assert_eq!(
        bits(biased.parameter_registry(), "output_projection.bias")?,
        [0, 0]
    );
    assert!(
        biasless
            .parameter_registry()
            .get("output_projection.bias")
            .is_none()
    );
    Ok(())
}

fn names(registry: &BurnParameterRegistry) -> Vec<&str> {
    registry
        .entries()
        .iter()
        .map(BurnParameterRegistryEntry::canonical_name)
        .collect()
}

fn bits(
    registry: &BurnParameterRegistry,
    canonical_name: &str,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let entry = registry
        .get(canonical_name)
        .ok_or("missing initialized parameter")?;
    let data = if let Some(tensor) = entry.rank_one_tensor() {
        tensor.clone().without_autodiff().into_data()
    } else if let Some(tensor) = entry.rank_two_tensor() {
        tensor.clone().without_autodiff().into_data()
    } else {
        return Err("initialized parameter has unsupported rank".into());
    };
    assert_eq!(data.dtype(), DType::F32);
    let expected_shape = entry
        .shape()
        .dimensions()
        .iter()
        .copied()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(
        data.shape().as_slice(),
        expected_shape.as_slice(),
        "{canonical_name} has the wrong Burn storage shape"
    );
    Ok(data
        .as_slice::<f32>()?
        .iter()
        .map(|value| value.to_bits())
        .collect())
}

fn assert_canonical_tiny_generation(
    registry: &BurnParameterRegistry,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        names(registry),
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
    let expected = [
        ("input_projection.weight", 0xBE9E_2D6B),
        ("blocks.00000000.normalization_scale", 0x3F80_0000),
        ("blocks.00000000.up_projection.weight", 0xBF21_9F10),
        ("blocks.00000000.gate_projection.weight", 0x3F98_6B26),
        ("blocks.00000000.down_projection.weight", 0xBEAB_1EAB),
        ("final_normalization.normalization_scale", 0x3F80_0000),
        ("output_projection.weight", 0x3F7A_C237),
        ("output_projection.bias", 0),
    ];
    for (name, expected_word) in expected {
        assert_eq!(bits(registry, name)?, [expected_word], "{name}");
    }
    assert_eq!(
        registry.generation_id().as_str(),
        "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab"
    );
    Ok(())
}
