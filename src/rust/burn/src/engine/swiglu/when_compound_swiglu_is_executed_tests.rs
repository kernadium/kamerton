//! Shared compound-store discriminators, independent of the production adjoint formula.

use super::*;
use burn::tensor::TensorData;
use std::error::Error;

fn check_compound_store(device: &burn::tensor::Device) -> Result<(), Box<dyn Error>> {
    let up = Tensor::<2>::from_data(TensorData::new(vec![-3.875_f32], [1, 1]), device)
        .cast(FloatDType::BF16)
        .require_grad();
    let gate = Tensor::<2>::from_data(TensorData::new(vec![-4.0_f32], [1, 1]), device)
        .cast(FloatDType::BF16)
        .require_grad();
    let output = activate_stored(up.clone(), gate);
    let observed = output.clone().without_autodiff().into_data();
    let silu = -4.0_f64 / (1.0 + 4.0_f64.exp());
    // Wide independent evaluation followed by binary32 then RNE BF16; do not use
    // half::bf16::from_f64, whose separate conversion defects are retained evidence.
    let expected = burn::tensor::bf16::from_f32((-3.875 * silu) as f32);
    assert_eq!(expected.to_bits(), 0x3e8f);
    let premature =
        burn::tensor::bf16::from_f32(-3.875 * burn::tensor::bf16::from_f32(silu as f32).to_f32());
    assert_ne!(expected.to_bits(), premature.to_bits());
    assert_eq!(observed.as_slice::<burn::tensor::bf16>()?[0], expected);
    let gradients = (output.cast(FloatDType::F32) * -3.953125).sum().backward();
    let gradient = up.grad(&gradients).ok_or("up gradient absent")?.into_data();
    let expected = burn::tensor::bf16::from_f32((-3.953125 * silu) as f32);
    assert_eq!(expected.to_bits(), 0x3e92);
    let premature = burn::tensor::bf16::from_f32(
        -3.953125 * burn::tensor::bf16::from_f32(silu as f32).to_f32(),
    );
    assert_ne!(expected.to_bits(), premature.to_bits());
    assert_eq!(gradient.as_slice::<burn::tensor::bf16>()?[0], expected);
    Ok(())
}

#[cfg(feature = "cpu")]
#[test]
fn should_store_only_the_compound_output_and_direct_up_adjoint_on_cpu() -> Result<(), Box<dyn Error>>
{
    // Given: a finite discriminator whose internal SiLU round changes both declared outputs.
    let device = crate::graph_support::cpu_autodiff_device();
    // When: execute the same production compound operator on the explicit CPU route.
    let result = check_compound_store(&device);
    // Then: the independent wide equations reject the premature SiLU store.
    result
}

#[cfg(feature = "rocm")]
#[test]
fn should_store_only_the_compound_output_and_direct_up_adjoint_on_rocm()
-> Result<(), Box<dyn Error>> {
    // Given: the identical discriminator and the explicitly selected ROCm device.
    let device = crate::graph_support::rocm_autodiff_device(0);
    // When: execute the shared production compound operator on the actual GPU route.
    let result = check_compound_store(&device);
    // Then: its declared stores obey the same independent wide equations.
    result
}
