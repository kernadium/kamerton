//! Independent discriminators for produced parameters and q8 codec finite branches.

use super::*;
use crate::backend_adapter::read_device_status;

#[test]
fn should_refuse_scale_when_q8_decode_codebook_is_finite() -> Result<(), Box<dyn std::error::Error>>
{
    // Given: canonical finite book/codes, but a nonfinite stored scale.
    let device = crate::graph_support::cpu_autodiff_device();
    let book = super::super::authenticated_codebook(kamerton_dtypes::BlockwiseQ8MomentKind::First)?;
    let decoded = decode_blocks(
        Tensor::<2>::zeros([1, 1], (&device, DType::F32)),
        Tensor::from_data(TensorData::new(vec![127_u8], [1, 1]), (&device, DType::U8)),
        Tensor::full([1], f32::INFINITY, (&device, DType::F32)),
        Tensor::from_data(TensorData::new(book.to_vec(), [256]), (&device, DType::F32)),
        Q8SignKind::Signed,
        1,
    );
    // When: the real decoder computes its finite flag without any AdamW moment guard.
    let data = Transaction::default()
        .register(decoded.finite)
        .try_execute()?;
    // Then: deleting ONLY the decoder scale-finite conjunction makes this fail.
    assert!(!read_device_status(&data[0])?);
    Ok(())
}

#[test]
fn should_preserve_finite_output_scale_when_q8_input_reaches_fp32_maximum()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the largest finite input. abs/max cannot overflow a finite binary32 value.
    let device = crate::graph_support::cpu_autodiff_device();
    let book = super::super::authenticated_codebook(kamerton_dtypes::BlockwiseQ8MomentKind::First)?;
    let encoded = encode_blocks(
        Tensor::from_data(
            TensorData::new(vec![f32::MAX], [1, 1]),
            (&device, DType::F32),
        ),
        Tensor::from_data(TensorData::new(book.to_vec(), [256]), (&device, DType::F32)),
        Q8SignKind::Signed,
        1,
    );
    // When: actual encoder emits scale and code at the finite range boundary.
    let data = Transaction::default()
        .register(encoded.codes)
        .register(encoded.scales)
        .register(encoded.finite)
        .try_execute()?;
    // Then: scale remains exactly MAX and code is canonical; no unsafe output injection is needed.
    assert_eq!(data[0].as_slice::<u8>()?, &[255]);
    assert_eq!(data[1].as_slice::<f32>()?[0].to_bits(), f32::MAX.to_bits());
    assert!(read_device_status(&data[2])?);
    Ok(())
}
use burn::tensor::{DType, TensorData, Transaction};
use kamerton_configuration::{OptimizerConfiguration, OptimizerVariant};

#[test]
fn should_refuse_produced_parameter_when_inputs_and_produced_moments_are_finite()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: an admitted finite learning rate and moments whose adaptive update overflows.
    let device = crate::graph_support::cpu_autodiff_device();
    let configuration = OptimizerConfiguration::new(
        OptimizerVariant::AdamW32,
        f64::from(f32::MAX),
        0.9,
        0.999,
        1e-8,
        0.0,
    )?;
    let scalars = OptimizerStepScalars::new(&configuration);
    let transition = apply_adamw(
        AdamProgramInput::<1> {
            active: None,
            parameter: Tensor::zeros([1], (&device, DType::F32)),
            gradient: Tensor::zeros([1], (&device, DType::F32)),
            current_first: Tensor::full([1], 100.0, (&device, DType::F32)),
            current_second: Tensor::ones([1], (&device, DType::F32)),
            next_first_products: Tensor::full([1], scalars.beta_one(), (&device, DType::F32)),
            next_second_products: Tensor::full([1], scalars.beta_two(), (&device, DType::F32)),
        },
        scalars,
        false,
    );
    // When: only the produced parameter becomes infinity; neither produced moment does.
    let data = Transaction::default()
        .register(transition.parameter)
        .register(transition.first_moment)
        .register(transition.second_moment)
        .register(transition.finite)
        .try_execute()?;
    // Then: deleting the produced-parameter guard independently makes this test fail.
    assert!(!data[0].as_slice::<f32>()?[0].is_finite());
    assert!(data[1].as_slice::<f32>()?[0].is_finite());
    assert!(data[2].as_slice::<f32>()?[0].is_finite());
    assert!(!read_device_status(&data[3])?);
    Ok(())
}

#[rstest::rstest]
#[case::nan(f32::NAN)]
#[case::infinity(f32::INFINITY)]
fn should_refuse_q8_output_when_block_values_are_nonfinite(
    #[case] fault: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: finite canonical codebook, with nonfinite data entering the actual encoder.
    let device = crate::graph_support::cpu_autodiff_device();
    let book = super::super::authenticated_codebook(kamerton_dtypes::BlockwiseQ8MomentKind::First)?;
    let encoded = encode_blocks(
        Tensor::from_data(TensorData::new(vec![fault], [1, 1]), (&device, DType::F32)),
        Tensor::from_data(TensorData::new(book.to_vec(), [256]), (&device, DType::F32)),
        Q8SignKind::Signed,
        1,
    );
    // When: q8 encoding checks block values AND produced scale, independently of AdamW.
    let data = Transaction::default()
        .register(encoded.scales)
        .register(encoded.finite)
        .try_execute()?;
    // Then: actual codec nonfinite output cannot be accepted as valid q8 state.
    assert!(!read_device_status(&data[1])?);
    if fault.is_infinite() {
        assert!(data[0].as_slice::<f32>()?[0].is_infinite());
    }
    Ok(())
}

#[test]
fn should_refuse_unused_nonfinite_codebook_when_decoded_and_encoded_values_are_finite()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: canonical zero code, positive-zero scale; only an UNUSED book entry is NaN.
    let device = crate::graph_support::cpu_autodiff_device();
    let mut book =
        super::super::authenticated_codebook(kamerton_dtypes::BlockwiseQ8MomentKind::First)?;
    book[0] = f32::NAN;
    let book = Tensor::from_data(TensorData::new(book.to_vec(), [256]), (&device, DType::F32));
    let values = Tensor::<2>::zeros([1, 1], (&device, DType::F32));
    let codes = Tensor::from_data(TensorData::new(vec![127_u8], [1, 1]), (&device, DType::U8));
    let scales = Tensor::<1>::zeros([1], (&device, DType::F32));
    let decoded = decode_blocks(
        values.clone(),
        codes,
        scales,
        book.clone(),
        Q8SignKind::Signed,
        1,
    );
    let encoded = encode_blocks(values, book, Q8SignKind::Signed, 1);
    // When: both codec branches execute on finite values with the unused invalid book word.
    let data = Transaction::default()
        .register(decoded.values)
        .register(encoded.scales)
        .register(decoded.finite)
        .register(encoded.finite)
        .try_execute()?;
    // Then: deleting either full-codebook check is independently detected.
    assert!(
        data[0]
            .as_slice::<f32>()?
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(
        data[1]
            .as_slice::<f32>()?
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(!read_device_status(&data[2])?);
    assert!(!read_device_status(&data[3])?);
    Ok(())
}
