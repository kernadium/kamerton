//! Actual eager host tensor receipts, never ROCm qualification or synthetic capability evidence.

use super::*;
use crate::engine::diagnostic_tape::DiagnosticBlockTape;
use burn::tensor::{Device, FloatDType};

fn tensor(values: [[f32; 2]; 2]) -> Tensor<2> {
    Tensor::from_floats(values, &Device::flex().autodiff()).cast(FloatDType::BF16)
}

#[rstest::rstest]
#[case::bf16(FloatDType::BF16)]
#[case::fp32(FloatDType::F32)]
fn should_read_exact_opt_in_stores_without_consuming_or_changing_their_host_tensor_sources(
    #[case] dtype: FloatDType,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: both real CPU stored dtypes, including signed zero, without any ROCm query.
    // When: the same read-only boundary captures the actual selected store twice.
    exercise_store_capture(dtype)?;
    // Then: each helper proves exact bits/order, dtype/shape refusal and unchanged sources.
    Ok(())
}

fn exercise_store_capture(dtype: FloatDType) -> Result<(), Box<dyn std::error::Error>> {
    let tensor = |values| tensor(values).cast(dtype);
    let tape = DiagnosticTape {
        blocks: vec![DiagnosticBlockTape {
            activation: tensor([[0.5, -0.0], [1.0, -2.0]]),
            gate_preactivation: tensor([[-0.5, 0.25], [2.0, -1.0]]),
            residual_output: tensor([[4.0, 0.0], [-4.0, 0.125]]),
        }]
        .into_boxed_slice(),
        final_activation: tensor([[0.25, -0.25], [0.75, -0.75]]),
    };
    let storage = DType::from(dtype);
    let foreign = if storage == DType::BF16 {
        DType::F32
    } else {
        DType::BF16
    };
    assert!(tape.require_shapes(2, 2, 2, 1, storage));
    assert!(!tape.require_shapes(2, 2, 3, 1, storage));
    assert!(!tape.require_shapes(2, 2, 2, 1, foreign));
    let before = tape.blocks[0].activation.clone().into_data();
    // When: the explicit read-only boundary captures the actual same handles twice.
    let first = capture(&tape, "host-only-capture")?;
    let second = capture(&tape, "host-only-capture")?;
    // Then: shape, exact scalar bits/order and independent stable immutable values survive.
    assert_eq!(first.batch_identity, "host-only-capture");
    assert_eq!(first.blocks.len(), 1);
    assert_eq!(first.blocks[0].activation, second.blocks[0].activation);
    assert_eq!(
        first.blocks[0]
            .activation
            .values()
            .values()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        [0.5_f64, -0.0, 1.0, -2.0].map(f64::to_bits)
    );
    assert_eq!(
        first.blocks[0].gate_preactivation.values().values(),
        [-0.5, 0.25, 2.0, -1.0]
    );
    assert_eq!(
        first.blocks[0].residual_output.values().values(),
        [4.0, 0.0, -4.0, 0.125]
    );
    assert_eq!(
        first.final_activation.values().values(),
        [0.25, -0.25, 0.75, -0.75]
    );
    assert_eq!(before, tape.blocks[0].activation.clone().into_data());
    Ok(())
}

#[rstest::rstest]
#[case::wrong_dtype(TensorData::from([[0.5_f32, -0.5], [1.0, -1.0]]))]
#[case::wrong_shape(TensorData::from([bf16::from_f32(0.5)]))]
#[case::nonfinite(TensorData::from([[bf16::NAN, bf16::ZERO], [bf16::ONE, bf16::ONE]]))]
fn should_refuse_wrong_dtype_shape_and_nonfinite_values_before_publishing_a_matrix(
    #[case] value: TensorData,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: one actual BF16 matrix and independently malformed boundary payloads.
    let source = tensor([[0.5, -0.5], [1.0, -1.0]]);
    // When: each malformed payload reaches the same actual boundary decoder.
    // Then: no partially valid diagnostic matrix can escape.
    assert!(matrix(&source, value).is_err());
    Ok(())
}
