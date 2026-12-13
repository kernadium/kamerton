//! Model-initialization and first resident ROCm graph-segment tests.

use std::error::Error;

use kamerton_configuration::{
    AdmittedConfiguration, configuration_sha256, parse_configuration, validate_configuration,
};

#[cfg(feature = "rocm")]
use super::manual_reference::assertions::assert_binary32_bits;
use super::*;

#[test]
fn should_publish_complete_registry_when_host_model_is_initialized() -> Result<(), Box<dyn Error>> {
    // Given: one small authenticated graph-only configuration.
    let configuration = configuration()?;

    // When: the retained eager host constructor initializes its complete generation.
    let engine = initialize(
        &configuration,
        &crate::test_support::initialization_input(0)?,
    )?;

    // Then: canonical first-block state and authenticated execution identity are retained.
    assert_eq!(engine.parameter_registry().len(), 8);
    assert!(
        engine
            .parameter_registry()
            .get("blocks.00000000.normalization_scale")
            .is_some()
    );
    assert_eq!(
        engine.execution_configuration(),
        configuration.execution_configuration()
    );
    #[cfg(feature = "rocm")]
    assert_eq!(engine.runtime_route, BurnRuntimeRoute::HostFlex);
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_refuse_host_owner_when_rocm_training_segment_is_requested() -> Result<(), Box<dyn Error>>
{
    // Given: a complete generation initialized on the retained host-only route.
    let engine = initialize(
        &configuration()?,
        &crate::test_support::initialization_input(0)?,
    )?;
    let residual_stream = [3.0_f32, 4.0, 3.0, 4.0];
    let result_gradient = [1.0_f32, 2.0, 3.0, 4.0];

    // When: the ROCm-only training segment receives that owner.
    let observed = execute_first_block_rms_norm_bf16_training_unregistered(
        &engine,
        &residual_stream,
        &result_gradient,
    );

    // Then: it refuses before selecting or synchronizing a physical device.
    assert_eq!(observed, Err(BurnRmsNormTrainingError::WrongRuntimeRoute));
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_match_independent_manual_values_when_rocm_rms_norm_trains() -> Result<(), Box<dyn Error>>
{
    use burn::tensor::bf16;

    // Given: an exact two-row RMSNorm witness and a complete generation on physical ROCm device 0.
    let configuration = crate::test_support::with_execution(
        configuration()?,
        &crate::process::test_admitted_execution(),
    )?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    let residual_stream = [3.0_f32, 4.0, 3.0, 4.0];
    let result_gradient = [1.0_f32, 2.0, 3.0, 4.0];

    // When: Burn executes forward and reverse without an intermediate host boundary.
    let observed = execute_first_block_rms_norm_bf16_training_unregistered(
        &engine,
        &residual_stream,
        &result_gradient,
    )?;

    // Then: independently hand-expanded RMS equations match every declared boundary exactly.
    assert_eq!(observed.shape().dimensions(), &[2, 2]);
    assert_eq!(
        observed.parameter_generation_id(),
        engine.parameter_generation_id()
    );
    assert_eq!(
        bfloat16_bits(observed.normalized()),
        bfloat16_bits(&[
            bf16::from_f32(0.75),
            bf16::from_f32(1.0),
            bf16::from_f32(0.75),
            bf16::from_f32(1.0),
        ])
    );
    assert_binary32_bits(observed.mean_square(), &[12.5, 12.5]);
    assert_binary32_bits(observed.inverse_root_mean_square(), &[0.25, 0.25]);
    assert_eq!(
        bfloat16_bits(observed.residual_stream_gradient()),
        bfloat16_bits(&[
            bf16::from_f32(-0.0078125),
            bf16::from_f32(0.15625),
            bf16::from_f32(0.1640625),
            bf16::from_f32(0.21875),
        ])
    );
    assert_binary32_bits(observed.normalization_scale_gradient(), &[3.0, 6.0]);
    assert_eq!(observed.activation_data_type().identifier(), "bf16");
    assert_eq!(observed.wide_data_type().identifier(), "fp32");
    assert_eq!(observed.fusion_enabled(), cfg!(feature = "fusion"));
    Ok(())
}

pub(super) fn configuration() -> Result<AdmittedConfiguration, Box<dyn Error>> {
    configuration_with_dimensions(2, 2, 2, 1, 2, true)
}

pub(super) fn configuration_with_dimensions(
    input_width: i32,
    model_width: i32,
    intermediate_width: i32,
    block_count: i32,
    output_width: i32,
    output_bias: bool,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let source = String::from_utf8(crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "1a",
        "bf16",
        "configuration",
    )?)?;
    let payload = source
        .replacen(
            "\"accumulation_dtype\":\"fp64\"",
            "\"accumulation_dtype\":\"fp32\"",
            1,
        )
        .replacen("\"batch_size\":4", "\"batch_size\":2", 1)
        .replacen(
            "\"block_count\":2",
            &format!("\"block_count\":{block_count}"),
            1,
        )
        .replacen(
            "\"input_width\":64",
            &format!("\"input_width\":{input_width}"),
            1,
        )
        .replacen(
            "\"intermediate_width\":170",
            &format!("\"intermediate_width\":{intermediate_width}"),
            1,
        )
        .replacen(
            "\"model_width\":64",
            &format!("\"model_width\":{model_width}"),
            1,
        )
        .replacen(
            "\"output_bias\":true",
            &format!("\"output_bias\":{output_bias}"),
            1,
        )
        .replacen(
            "\"output_width\":64",
            &format!("\"output_width\":{output_width}"),
            1,
        )
        .replacen(
            "\"rms_epsilon\":9.5367431640625e-7",
            "\"rms_epsilon\":3.5",
            1,
        )
        .into_bytes();
    let digest = configuration_sha256(&payload);
    let byte_count = u64::try_from(payload.len())?;
    Ok(validate_configuration(parse_configuration(
        &payload, byte_count, &digest,
    )?)?)
}

#[cfg(feature = "rocm")]
fn bfloat16_bits(values: &[burn::tensor::bf16]) -> Vec<u16> {
    values.iter().map(|value| value.to_bits()).collect()
}
