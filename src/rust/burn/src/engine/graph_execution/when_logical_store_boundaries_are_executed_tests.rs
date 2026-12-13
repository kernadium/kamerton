//! Independent dyadic discriminators for affine-head stores and FP32 master gradients.

use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};
use std::error::Error;

use super::cached_primitives::parameter_round_in;
use super::projection::{ProjectionContext, project_with_dtype};

fn head_store(device: &Device) -> Result<(), Box<dyn Error>> {
    let left = Tensor::<2>::from_data([[1.0_f32, 0.5]], device).cast(FloatDType::BF16);
    let weight = Tensor::<2>::from_data([[1.0_f32], [0.0078125]], device).cast(FloatDType::BF16);
    let bias = Tensor::<1>::from_data([0.001953125_f32], device).require_grad();
    let failure = ProjectionContext::default();
    let dot = project_with_dtype(left, weight, failure.clone(), DType::F32);
    let wide_bias = parameter_round_in(bias, FloatDType::BF16).wide;
    let output = (dot + wide_bias.unsqueeze::<2>())
        .cast(FloatDType::BF16)
        .into_data();
    assert!(failure.detail().is_none());
    // 1 + 2^-8 + 2^-9 rounds once to 1 + 2^-7. A pre-bias BF16 store gives 1.
    assert_eq!(
        output.as_slice::<burn::tensor::bf16>()?[0].to_bits(),
        0x3f81
    );
    Ok(())
}

fn master_gradients(device: &Device) -> Result<(), Box<dyn Error>> {
    let seed = Tensor::<2>::from_data(
        TensorData::new(vec![1.0_f32, 0.0078125, 0.00390625], [3, 1]),
        device,
    )
    .cast(FloatDType::BF16);
    let master = Tensor::<1>::from_data([257.0_f32 / 256.0], device).require_grad();
    let super::cached_primitives::PreparedVector { stored, wide } =
        parameter_round_in(master.clone(), FloatDType::BF16);
    assert_eq!(
        stored.into_data().as_slice::<burn::tensor::bf16>()?[0].to_bits(),
        0x3f80
    );
    let gradients = (wide.unsqueeze::<2>() * seed.clone().cast(FloatDType::F32))
        .sum()
        .backward();
    let gradient = master
        .grad(&gradients)
        .ok_or("bias gradient absent")?
        .into_data();
    assert_eq!(
        gradient.as_slice::<f32>()?[0].to_bits(),
        (259.0_f32 / 256.0).to_bits()
    );
    let residual = Tensor::<2>::from_data(TensorData::new(vec![1.0_f32; 3], [3, 1]), device)
        .cast(FloatDType::BF16)
        .require_grad();
    let scale = Tensor::<1>::from_data([257.0_f32 / 256.0], device).require_grad();
    let graph = super::rms_norm_training::build_stored_rms_norm_graph(residual, scale.clone(), 3.0);
    let gradients = (graph.normalized.cast(FloatDType::F32) * seed.cast(FloatDType::F32))
        .sum()
        .backward();
    let gradient = scale
        .grad(&gradients)
        .ok_or("scale gradient absent")?
        .into_data();
    assert_eq!(
        gradient.as_slice::<f32>()?[0].to_bits(),
        (259.0_f32 / 512.0).to_bits()
    );
    assert_ne!(
        burn::tensor::bf16::from_f32(259.0 / 512.0).to_f32(),
        259.0 / 512.0
    );
    Ok(())
}

#[cfg(feature = "cpu")]
#[test]
fn should_preserve_affine_single_store_and_binary32_master_adjoints_on_cpu()
-> Result<(), Box<dyn Error>> {
    // Given: independently derived dyadic cases that the reviewed premature rounds change.
    let device = crate::graph_support::cpu_autodiff_device();
    // When: exercise the production affine projection/round-in and RMS graph on Flex.
    head_store(&device)?;
    // Then: the affine output and both non-BF16-representable master gradients remain exact.
    master_gradients(&device)
}

#[cfg(feature = "rocm")]
#[test]
fn should_preserve_affine_single_store_and_binary32_master_adjoints_on_rocm()
-> Result<(), Box<dyn Error>> {
    // Given: identical dyadic discriminators on the explicitly selected ROCm device.
    let device = crate::graph_support::rocm_autodiff_device(0);
    // When: exercise the same shared production operators on that device.
    head_store(&device)?;
    // Then: GPU execution owes the same independently derived store and gradient words.
    master_gradients(&device)
}
