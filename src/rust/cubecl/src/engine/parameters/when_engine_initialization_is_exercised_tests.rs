//! Complete initialization KATs through the available physical CubeCL CPU runtime.

use cubecl::prelude::CubeElement;
use kamerton_determinism::test_support::CountingUnitMath;
use kamerton_determinism::{NormalAddress, RandomInputError, normal_address};
use kamerton_host_parameters::{
    ParameterInitializationError, materialize_parameter_entries_with_math,
};
use std::error::Error;

use super::test_support::configuration;
use super::{InitializedCubeClEngine, initialization::initialize_parameters_with_math, initialize};

#[test]
fn should_publish_canonical_generation_when_cpu_runtime_initializes_engine()
-> Result<(), Box<dyn Error>> {
    // Given: an authenticated tiny biased configuration and the admitted strict scalar provider.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;

    // When: rust_cubecl prepares every host value, uploads every parameter, and synchronizes atomically.
    let engine = initialize(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;

    // Then: exact order, values, generation identity, and retained configuration match rust_educational KATs.
    assert_eq!(
        names(&engine),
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
    assert_eq!(bits(&engine, "input_projection.weight")?, [0xBE9E_2D6B]);
    assert_eq!(
        bits(&engine, "blocks.00000000.up_projection.weight")?,
        [0xBF21_9F10]
    );
    assert_eq!(
        bits(&engine, "blocks.00000000.gate_projection.weight")?,
        [0x3F98_6B26]
    );
    assert_eq!(
        bits(&engine, "blocks.00000000.down_projection.weight")?,
        [0xBEAB_1EAB]
    );
    assert_eq!(bits(&engine, "output_projection.weight")?, [0x3F7A_C237]);
    assert_eq!(
        bits(&engine, "blocks.00000000.normalization_scale")?,
        [0x3F80_0000]
    );
    assert_eq!(
        bits(&engine, "final_normalization.normalization_scale")?,
        [0x3F80_0000]
    );
    assert_eq!(bits(&engine, "output_projection.bias")?, [0]);
    assert_eq!(
        engine.parameter_generation_id().as_str(),
        "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab"
    );
    assert_eq!(
        engine.model_configuration(),
        *configuration.model_configuration()
    );
    Ok(())
}

#[test]
fn should_materialize_complete_inventory_when_bias_modes_differ() -> Result<(), Box<dyn Error>> {
    // Given: two authenticated, multi-block configurations differing only by output-head bias.
    let biasless_configuration = configuration(2, 3, 4, 2, 2, false)?;
    let biased_configuration = configuration(2, 3, 4, 2, 2, true)?;

    // When: both complete generations initialize through independent fresh CPU allocations.
    let biasless = initialize(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &crate::engine::test_support::initialization_configuration(&biasless_configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let biased = initialize(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &crate::engine::test_support::initialization_configuration(&biased_configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;

    // Then: the full 4*L+3(+bias) inventories, shapes, and shared bytes remain exact.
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
            biasless_entry.map(|entry| entry.shape().dimensions()),
            Some(dimensions)
        );
        assert_eq!(
            biased_entry.map(|entry| entry.shape().dimensions()),
            Some(dimensions)
        );
        assert_eq!(bits(&biasless, name)?, bits(&biased, name)?);
    }
    assert_eq!(
        biased
            .parameter_registry()
            .get("output_projection.bias")
            .map(|entry| entry.shape().dimensions()),
        Some([2].as_slice())
    );
    assert_eq!(bits(&biased, "output_projection.bias")?, [0, 0]);
    assert!(
        biasless
            .parameter_registry()
            .get("output_projection.bias")
            .is_none()
    );
    assert_ne!(
        biasless.parameter_generation_id(),
        biased.parameter_generation_id()
    );
    Ok(())
}

#[test]
fn should_publish_nothing_when_math_refuses_after_partial_materialization()
-> Result<(), Box<dyn Error>> {
    // Given: a provider that refuses after two accepted normal values.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let mut math = CountingUnitMath::fail_at_logarithm(3);

    // When: private host materialization reaches the third logarithm operation.
    let observed =
        materialize_parameter_entries_with_math(configuration.model_configuration(), 0, &mut math);

    // Then: the exact refusal escapes with no registry or runtime allocation returned.
    assert!(matches!(
        observed,
        Err(ParameterInitializationError::Random(
            RandomInputError::StrictScalarSemanticsUnsupported
        ))
    ));
    assert_eq!(math.operation_count(), 7);
    assert_eq!(math.logarithm_count(), 3);
    Ok(())
}

#[test]
fn should_match_row_major_kat_when_test_math_is_injected() -> Result<(), Box<dyn Error>> {
    // Given: an asymmetric full inventory and a deterministic scalar provider.
    let configuration = configuration(2, 3, 2, 1, 2, true)?;
    let mut math = CountingUnitMath::unlimited();

    // When: the same production traversal and upload boundary consumes the test provider.
    let device = cubecl::Device::Cpu(cubecl::cpu::CpuDevice);
    let client = device.client();
    let registry = initialize_parameters_with_math::<_>(
        &client,
        configuration.model_configuration(),
        0,
        &mut math,
    )?;

    // Then: row-major input bits and the complete fingerprint retain the established rust_educational KAT.
    let entry = registry
        .get("input_projection.weight")
        .ok_or("missing input projection")?;
    let bytes = device
        .client()
        .read_one(entry.tensor().handle.clone())
        .map_err(|error| error.to_string())?;
    assert_eq!(
        f32::from_bytes(&bytes)
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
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
fn should_retain_frozen_boundaries_when_normal_addresses_are_scheduled() {
    // Given: the first, parity-shifted, and maximum finite normal coordinates.
    let first = normal_address(0, 11, 0);
    let parity = normal_address(7, 11, 1);
    let maximum = normal_address(300_000_001, u64::MAX, 255);

    // When: rust_cubecl schedules the first, parity-shifted and maximum normal coordinates.
    // Then: every field retains the complete frozen PRNG-001 tuple.
    let summary = |address: NormalAddress| {
        (
            address.stream_id(),
            address.block_counter(),
            address.first_lane(),
            address.second_lane(),
        )
    };
    assert_eq!(first.map(summary), Ok((0x1800_0000_0000_0000, 11, 0, 1)));
    assert_eq!(parity.map(summary), Ok((0x1800_0000_0000_0380, 11, 2, 3)));
    assert_eq!(
        maximum.map(summary),
        Ok((0x1800_0008_F0D1_80FF, u64::MAX, 2, 3))
    );
    assert_eq!(
        normal_address(300_000_002, 0, 0),
        Err(RandomInputError::RandomMatrixOrdinalOutOfRange)
    );
    assert_eq!(
        normal_address(0, 0, 256),
        Err(RandomInputError::SamplerAttemptOutOfRange)
    );
}

fn names(engine: &InitializedCubeClEngine) -> Vec<&str> {
    engine
        .parameter_registry()
        .entries()
        .iter()
        .map(|entry| entry.canonical_name())
        .collect()
}

fn bits(engine: &InitializedCubeClEngine, name: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let entry = engine
        .parameter_registry()
        .get(name)
        .ok_or("missing parameter")?;
    let bytes = cubecl::Device::Cpu(cubecl::cpu::CpuDevice)
        .client()
        .read_one(entry.tensor().handle.clone())
        .map_err(|error| error.to_string())?;
    assert_eq!(bytes.len(), entry.shape().element_count() as usize * 4);
    Ok(f32::from_bytes(&bytes)
        .iter()
        .map(|value| value.to_bits())
        .collect())
}
