//! Independent manual witnesses for the resident first-block projection segment.
//!
//! # Provider diagnostic scope
//!
//! `should_match_exact_representable_bfloat16_products_in_binary32_accumulation` checks literal
//! stored bfloat16 operands `[0.75, 1.0, 0.75, 1.0]` and `[-1.0, 0.5, 2.0, -0.25]` against the
//! independently evaluated exact fp32 weight-gradient words
//! `[0x3f400000, 0x3f800000, 0x3e400000, 0x3e800000]`. This route calls Burn's public library
//! selector, which chooses its strategy at runtime; this diagnostic is not accumulation, rounding,
//! native-instruction, tolerance, or route conformance admission.

use std::{error::Error, io};

use burn::tensor::{DType, Device, Tensor, TensorData, bf16};

use super::when_engine_initialization_is_exercised_tests::configuration;
use super::*;
use crate::engine::projection::output_typed_matmul_for_provider_diagnostic;
use crate::engine::rms_norm_training::upload_bfloat16_matrix;

const LITERAL_NORMALIZED: [f32; 4] = [0.75, 1.0, 0.75, 1.0];
const LITERAL_NORMALIZED_BFLOAT16_WORDS: [u16; 4] = [0x3f40, 0x3f80, 0x3f40, 0x3f80];
const LITERAL_GATE_GRADIENT: [f32; 4] = [-1.0, 0.5, 2.0, -0.25];
const LITERAL_GATE_GRADIENT_BFLOAT16_WORDS: [u16; 4] = [0xbf80, 0x3f00, 0x4000, 0xbe80];
const EXACT_GATE_WEIGHT_GRADIENT: [f32; 4] = [0.75, 1.0, 0.1875, 0.25];

#[test]
fn should_refuse_host_owner_when_projection_training_is_requested() -> Result<(), Box<dyn Error>> {
    // Given: a complete generation initialized on the retained host-only route.
    let engine = initialize(
        &configuration()?,
        &crate::test_support::initialization_input(0)?,
    )?;
    let residual_stream = [3.0_f32, 4.0, 3.0, 4.0];
    let branch_gradient = [1.0_f32, 2.0, 3.0, 4.0];

    // When: the ROCm-only composed projection segment receives that owner.
    let observed = execute_first_block_projections_bf16_training_unregistered(
        &engine,
        &residual_stream,
        &branch_gradient,
        &branch_gradient,
    );

    // Then: it refuses before selecting or synchronizing a physical device.
    assert_eq!(
        observed,
        Err(BurnProjectionTrainingError::RmsNormPrerequisite {
            source: BurnRmsNormTrainingError::WrongRuntimeRoute,
        })
    );
    Ok(())
}

#[test]
fn should_match_independent_manual_values_when_rocm_projections_train() -> Result<(), Box<dyn Error>>
{
    // Given: one complete physical ROCm generation and distinct branch-gradient witnesses.
    let configuration = crate::test_support::with_execution(
        configuration()?,
        &crate::process::test_admitted_execution(),
    )?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    engine.select_exact_wiring_route();
    let residual_stream = [3.0_f32, 4.0, 3.0, 4.0];
    let up_gradient = [1.0_f32, 2.0, 3.0, 4.0];
    let gate_gradient = [-1.0_f32, 0.5, 2.0, -0.25];
    let up_weight = read_parameter_matrix(&engine, "blocks.00000000.up_projection.weight")?;
    let gate_weight = read_parameter_matrix(&engine, "blocks.00000000.gate_projection.weight")?;
    let expected = manual_projection_training(
        &residual_stream,
        &up_gradient,
        &gate_gradient,
        &up_weight,
        &gate_weight,
    );

    // When: Burn executes RMSNorm and both projections on one tape with one final read boundary.
    let observed = execute_first_block_projections_bf16_training_unregistered(
        &engine,
        &residual_stream,
        &up_gradient,
        &gate_gradient,
    )?;

    // Then: exact stores and the reference-derived numeric predicate cover the declared outputs.
    // The numeric predicate is not evidence of a provider route or accumulation-rounding mode.
    assert_eq!(observed.projection_shape().dimensions(), &[2, 2]);
    assert_eq!(
        observed.parameter_generation_id(),
        engine.parameter_generation_id()
    );
    assert_bfloat16_bits(observed.up_projection(), &expected.up_projection);
    assert_bfloat16_bits(observed.gate_projection(), &expected.gate_projection);
    assert_bfloat16_bits(
        observed.residual_stream_gradient(),
        &expected.residual_stream_gradient,
    );
    assert_binary32_bits(
        observed.normalization_scale_gradient(),
        &expected.normalization_scale_gradient,
    );
    assert_binary32_bits(
        observed.up_projection_weight_gradient(),
        &expected.up_weight_gradient,
    );
    assert_binary32_weight_gradient_within_reference_derived_floor(
        observed.gate_projection_weight_gradient(),
        &expected.gate_weight_gradient,
        &expected.gate_weight_gradient_absolute_term_sums,
    );
    assert_eq!(observed.activation_data_type().identifier(), "bf16");
    assert_eq!(observed.parameter_data_type().identifier(), "fp32");
    assert_eq!(observed.fusion_enabled(), cfg!(feature = "fusion"));
    Ok(())
}

#[test]
fn should_store_exact_literal_bfloat16_operands_when_rocm_uploads_them()
-> Result<(), Box<dyn Error>> {
    // Given: the exact dyadic operands used by the gate-weight-gradient diagnostic.
    let device = Device::rocm(0);

    // When: each operand crosses the declared bfloat16 device-storage boundary independently.
    let normalized = upload_bfloat16_matrix(&LITERAL_NORMALIZED, [2, 2], &device).into_data();
    let gate_gradient = upload_bfloat16_matrix(&LITERAL_GATE_GRADIENT, [2, 2], &device).into_data();

    // Then: the stored input words are exactly the independently expected bfloat16 words.
    assert_eq!(
        bfloat16_words(&normalized)?,
        LITERAL_NORMALIZED_BFLOAT16_WORDS
    );
    assert_eq!(
        bfloat16_words(&gate_gradient)?,
        LITERAL_GATE_GRADIENT_BFLOAT16_WORDS
    );
    Ok(())
}

#[test]
fn should_match_exact_literal_weight_gradient_when_f32_provider_route_runs()
-> Result<(), Box<dyn Error>> {
    // Given: exact fp32 widenings of the stored bfloat16 operands.
    let device = Device::rocm(0);
    let normalized = upload_binary32_matrix(&LITERAL_NORMALIZED, [2, 2], &device);
    let gate_gradient = upload_binary32_matrix(&LITERAL_GATE_GRADIENT, [2, 2], &device);

    // When: Burn's default fp32 provider route evaluates the same transposed contraction.
    let observed = normalized
        .transpose()
        .matmul(gate_gradient)
        .transpose()
        .into_data();

    // Then: the independent fp32 route produces the exact analytically derived words.
    assert_binary32_bits(observed.as_slice::<f32>()?, &EXACT_GATE_WEIGHT_GRADIENT);
    Ok(())
}

#[test]
fn should_match_exact_representable_bfloat16_products_in_binary32_accumulation()
-> Result<(), Box<dyn Error>> {
    // Given: the exact stored bfloat16 operands, without RMSNorm, fusion, or autodiff composition.
    let device = Device::rocm(0);
    let normalized = upload_bfloat16_matrix(&LITERAL_NORMALIZED, [2, 2], &device);
    let gate_gradient = upload_bfloat16_matrix(&LITERAL_GATE_GRADIENT, [2, 2], &device);

    // When: the pinned provider performs the same bfloat16/bfloat16 -> fp32 contraction.
    let (observed, matmul_failures) = output_typed_matmul_for_provider_diagnostic(
        normalized.transpose(),
        gate_gradient,
        DType::F32,
    );
    let observed = observed.transpose();
    assert_eq!(observed.dims(), [2, 2]);
    assert_eq!(observed.dtype(), DType::F32);
    let observed = observed.into_data();
    if let Some(detail) = matmul_failures.detail() {
        return Err(io::Error::other(detail).into());
    }
    let observed = observed.as_slice::<f32>()?;
    assert!(observed.iter().all(|value| value.is_finite()));

    // Then: exactly representable products and sums reject the one-ULP defect.
    assert_binary32_bits(observed, &EXACT_GATE_WEIGHT_GRADIENT);
    Ok(())
}

struct ManualProjectionTraining {
    up_projection: Vec<bf16>,
    gate_projection: Vec<bf16>,
    residual_stream_gradient: Vec<bf16>,
    normalization_scale_gradient: Vec<f32>,
    up_weight_gradient: Vec<f32>,
    gate_weight_gradient: Vec<f32>,
    gate_weight_gradient_absolute_term_sums: Vec<f32>,
}

fn manual_projection_training(
    residual_stream: &[f32; 4],
    up_gradient: &[f32; 4],
    gate_gradient: &[f32; 4],
    up_weight: &[f32],
    gate_weight: &[f32],
) -> ManualProjectionTraining {
    let stored_residual = residual_stream.map(stored);
    let normalized = rms_normalized(&stored_residual);
    let stored_up_weight: Vec<_> = up_weight.iter().copied().map(stored).collect();
    let stored_gate_weight: Vec<_> = gate_weight.iter().copied().map(stored).collect();
    let stored_up_gradient = up_gradient.map(stored);
    let stored_gate_gradient = gate_gradient.map(stored);
    let up_projection = projection(&normalized, &stored_up_weight);
    let gate_projection = projection(&normalized, &stored_gate_weight);
    let up_input_gradient = projection_input_gradient(&stored_up_gradient, &stored_up_weight);
    let gate_input_gradient = projection_input_gradient(&stored_gate_gradient, &stored_gate_weight);
    let normalized_gradient: Vec<_> = up_input_gradient
        .iter()
        .zip(gate_input_gradient)
        .map(|(up, gate)| stored(*up + gate))
        .collect();
    let (residual_stream_gradient, normalization_scale_gradient) =
        rms_backward(&stored_residual, &normalized_gradient);
    let up_weight_gradient = projection_weight_gradient(&normalized, &stored_up_gradient);
    let (gate_weight_gradient, gate_weight_gradient_absolute_term_sums) =
        projection_weight_gradient_with_absolute_term_sums(&normalized, &stored_gate_gradient);
    ManualProjectionTraining {
        up_projection: up_projection.into_iter().map(bf16::from_f32).collect(),
        gate_projection: gate_projection.into_iter().map(bf16::from_f32).collect(),
        residual_stream_gradient: residual_stream_gradient
            .into_iter()
            .map(bf16::from_f32)
            .collect(),
        normalization_scale_gradient,
        up_weight_gradient,
        gate_weight_gradient,
        gate_weight_gradient_absolute_term_sums,
    }
}

fn rms_normalized(residual_stream: &[f32; 4]) -> [f32; 4] {
    let mut normalized = [0.0_f32; 4];
    for row in 0..2 {
        let offset = row * 2;
        let square_sum = residual_stream[offset] * residual_stream[offset]
            + residual_stream[offset + 1] * residual_stream[offset + 1];
        let inverse_rms = 1.0 / (square_sum / 2.0 + 3.5).sqrt();
        normalized[offset] = stored(residual_stream[offset] * inverse_rms);
        normalized[offset + 1] = stored(residual_stream[offset + 1] * inverse_rms);
    }
    normalized
}

fn projection(normalized: &[f32; 4], weight: &[f32]) -> Vec<f32> {
    let mut output = Vec::with_capacity(4);
    for row in 0..2 {
        for feature in 0..2 {
            let value = normalized[row * 2] * weight[feature * 2]
                + normalized[row * 2 + 1] * weight[feature * 2 + 1];
            output.push(stored(value));
        }
    }
    output
}

fn projection_input_gradient(gradient: &[f32; 4], weight: &[f32]) -> Vec<f32> {
    let mut output = Vec::with_capacity(4);
    for row in 0..2 {
        for model_index in 0..2 {
            let value = gradient[row * 2] * weight[model_index]
                + gradient[row * 2 + 1] * weight[2 + model_index];
            output.push(stored(value));
        }
    }
    output
}

fn projection_weight_gradient(normalized: &[f32; 4], gradient: &[f32; 4]) -> Vec<f32> {
    projection_weight_gradient_with_absolute_term_sums(normalized, gradient).0
}

fn projection_weight_gradient_with_absolute_term_sums(
    normalized: &[f32; 4],
    gradient: &[f32; 4],
) -> (Vec<f32>, Vec<f32>) {
    let mut values = Vec::with_capacity(4);
    let mut absolute_term_sums = Vec::with_capacity(4);
    for feature in 0..2 {
        for model_index in 0..2 {
            let first = gradient[feature] * normalized[model_index];
            let second = gradient[2 + feature] * normalized[2 + model_index];
            values.push(first + second);
            absolute_term_sums.push(first.abs() + second.abs());
        }
    }
    (values, absolute_term_sums)
}

fn rms_backward(residual: &[f32; 4], gradient: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut residual_gradient = Vec::with_capacity(4);
    let mut scale_gradient = vec![0.0_f32; 2];
    for row in 0..2 {
        let offset = row * 2;
        let square_sum =
            residual[offset] * residual[offset] + residual[offset + 1] * residual[offset + 1];
        let inverse_rms = 1.0 / (square_sum / 2.0 + 3.5).sqrt();
        let projection = (gradient[offset] * residual[offset]
            + gradient[offset + 1] * residual[offset + 1])
            / 2.0;
        let inverse_cubed = (inverse_rms * inverse_rms) * inverse_rms;
        for (feature, feature_scale_gradient) in scale_gradient.iter_mut().enumerate() {
            let index = offset + feature;
            residual_gradient.push(stored(
                gradient[index] * inverse_rms - (residual[index] * inverse_cubed) * projection,
            ));
            *feature_scale_gradient += gradient[index] * residual[index] * inverse_rms;
        }
    }
    (residual_gradient, scale_gradient)
}

pub(super) use super::manual_reference::block::read_parameter_matrix;

fn stored(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

fn upload_binary32_matrix(values: &[f32], shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(values.to_vec(), shape),
        (device, DType::F32),
    )
}

fn bfloat16_words(data: &TensorData) -> Result<Vec<u16>, Box<dyn Error>> {
    Ok(data
        .as_slice::<bf16>()?
        .iter()
        .map(|value| value.to_bits())
        .collect())
}

pub(super) fn assert_bfloat16_bits(observed: &[bf16], expected: &[bf16]) {
    let observed: Vec<_> = observed.iter().map(|value| value.to_bits()).collect();
    let expected: Vec<_> = expected.iter().map(|value| value.to_bits()).collect();
    assert_eq!(observed, expected);
}

pub(super) use super::manual_reference::assertions::{
    assert_binary32_bits, assert_binary32_weight_gradient_within_reference_derived_floor,
};
