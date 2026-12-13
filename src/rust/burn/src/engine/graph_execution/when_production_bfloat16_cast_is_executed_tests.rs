//! Exact sticky-bit KATs over the Tensor::cast route used by the actual model.

use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData, bf16};
use std::error::Error;

fn check(device: &Device) -> Result<(), Box<dyn Error>> {
    let input = [
        0x3f80_8000,
        0x3f80_8001,
        0x3f80_8002,
        0x3f80_8003,
        0x3f80_8004,
        0x3f80_8005,
        0x3f80_8006,
        0x3f80_8007,
        0x3f81_8000,
        0xbf80_8001,
        0x0000_8001,
        0x8000_8001,
        0x0000_0000,
        0x8000_0000,
    ];
    let expected = [
        0x3f80, 0x3f81, 0x3f81, 0x3f81, 0x3f81, 0x3f81, 0x3f81, 0x3f81, 0x3f82, 0xbf81, 0x0001,
        0x8001, 0x0000, 0x8000,
    ];
    let tensor = Tensor::<1>::from_data(
        TensorData::new(input.map(f32::from_bits).to_vec(), [input.len()]),
        (device, DType::F32),
    );
    let actual = tensor.cast(FloatDType::BF16).into_data();
    assert_eq!(
        actual
            .as_slice::<bf16>()?
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
    );
    Ok(())
}

#[cfg(feature = "cpu")]
#[test]
fn should_round_actual_model_cast_with_sticky_bits_and_even_ties_on_cpu()
-> Result<(), Box<dyn Error>> {
    // Given: literal IEEE words that distinguish pre.3's sticky-bit bug from exact RNE.
    let device = crate::graph_support::cpu_autodiff_device();
    // When: convert resident tensors using the model's production Tensor::cast, not TensorData.
    let result = check(&device);
    // Then: every frozen destination word includes the sign, tie and finite-subnormal controls.
    result
}

#[cfg(feature = "rocm")]
#[test]
fn should_round_actual_model_cast_with_sticky_bits_and_even_ties_on_rocm()
-> Result<(), Box<dyn Error>> {
    // Given: the same literal cast KATs and an explicitly selected ROCm device.
    let device = crate::graph_support::rocm_autodiff_device(0);
    // When: convert resident model tensors on the GPU, without a host conversion substitute.
    let result = check(&device);
    // Then: that route owes the same frozen RNE words, including finite subnormals.
    result
}
