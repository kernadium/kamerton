//! Exact accumulation and typed setup-refusal controls for the existing projection owner.

use std::error::Error;
#[cfg(feature = "rocm")]
use std::io;

use burn::tensor::{DType, Device, bf16};
#[cfg(feature = "rocm")]
use burn::tensor::{FloatDType, Tensor, Transaction};

use super::ProjectionContext;
#[cfg(feature = "rocm")]
use crate::engine::projection_training::{
    BurnProjectionTrainingError, resolve_projection_boundary,
};
use crate::engine::rms_norm_training::upload_bfloat16_matrix;

use super::output_typed_matmul_for_provider_diagnostic;

#[test]
fn should_preserve_fp32_accumulation_before_one_bf16_output_store() -> Result<(), Box<dyn Error>> {
    // Given: stored BF16 operands whose sum retains low-order FP32 information.
    let device = Device::flex();
    let left = upload_bfloat16_matrix(&[1.0, 0.0078125, -1.0], [1, 3], &device);
    let right = upload_bfloat16_matrix(&[1.0, 1.0, 1.0], [3, 1], &device);
    // When: the same output-typed primitive used by model projections executes on Flex.
    let (output, failures) = output_typed_matmul_for_provider_diagnostic(left, right, DType::BF16);
    // Then: accumulation precedes the single prescribed store; no setup failure is hidden.
    assert_eq!(output.dtype(), DType::BF16);
    assert_eq!(
        output.try_into_data()?.as_slice::<bf16>()?[0].to_bits(),
        0x3c00
    );
    assert_eq!(failures.detail(), None);
    Ok(())
}

#[test]
fn should_preserve_first_detail_when_multiple_matmul_setups_fail() {
    // Given: one operation's terminal setup-failure owner.
    let failures = ProjectionContext::default();
    // When: more than one lazy projection encounters a setup failure.
    failures.record("first".to_owned());
    failures.record("second".to_owned());
    // Then: the earliest concrete failure remains the terminal refusal.
    assert_eq!(failures.detail().as_deref(), Some("first"));
}

#[cfg(feature = "rocm")]
#[test]
fn should_return_typed_setup_refusal_when_projection_layout_overlaps() -> Result<(), Box<dyn Error>>
{
    // Given: a lawful Burn unfold view whose overlapping `[2,1]` strides cannot describe a
    // CubeK matrix. CubeK classifies those strides during setup before launching the matmul.
    let device = Device::rocm(0);
    let overlapping_left: Tensor<2> = Tensor::<1>::from_floats(
        [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        &device,
    )
    .cast(FloatDType::BF16)
    .unfold(0, 4, 2);
    let right = upload_bfloat16_matrix(&[1.0_f32; 8], [4, 2], &device);
    assert_eq!(overlapping_left.dims(), [4, 4]);

    // When: the fixed launcher records the real setup refusal and the terminal transaction
    // runs.
    let (private_continuation, matmul_failures) =
        output_typed_matmul_for_provider_diagnostic(overlapping_left, right, DType::BF16);
    let boundary = Transaction::default()
        .register(private_continuation)
        .try_execute();

    // Then: the private continuation is initialized, but terminal classification publishes no
    // tensor and prefers the exact typed setup refusal over any transaction result.
    let private_boundary = boundary
        .as_ref()
        .map_err(|error| io::Error::other(format!("private continuation failed: {error:?}")))?;
    let continuation = private_boundary
        .first()
        .ok_or_else(|| io::Error::other("private continuation was not returned"))?
        .as_slice::<bf16>()?;
    assert_eq!(continuation.len(), 8);
    assert!(continuation.iter().all(|value| value.to_bits() == 0));
    let observed = resolve_projection_boundary(boundary, &matmul_failures);
    let detail = match observed {
        Err(BurnProjectionTrainingError::MatmulSetup { detail }) => detail,
        Err(error) => return Err(io::Error::other(format!("wrong refusal: {error}")).into()),
        Ok(_) => return Err(io::Error::other("setup refusal published a tensor").into()),
    };
    assert!(detail.contains("Invalid or non-contiguous matrix layout"));
    Ok(())
}
