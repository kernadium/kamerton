//! Behavior tests for the backend-free tensor-conversion facade operation.

use std::error::Error;

use kamerton_contracts::v1::TensorShape;
use rstest::rstest;

use super::{
    BFloat16, ElementDataType, NormalizedLayoutTransform, Tensor, TensorConversionError,
    TensorElement, TensorView, TensorViewClass, convert_tensor,
};

#[derive(Clone, Copy, Debug)]
enum DestinationRoute {
    Binary32,
    BFloat16,
}

#[rstest]
#[case::binary32(DestinationRoute::Binary32)]
#[case::bfloat16(DestinationRoute::BFloat16)]
fn should_return_fresh_canonical_result_when_strided_view_is_converted(
    #[case] route: DestinationRoute,
) -> Result<(), Box<dyn Error>> {
    // Given: a noncontiguous binary64 view whose inaccessible gap contains a nonfinite sentinel.
    let storage = Tensor::new(
        vec![1.0_f64, 2.0, 3.0, f64::NAN, 4.0, 5.0, 6.0],
        TensorShape::new(&[7])?,
    )?;
    let source = storage.admit_view(
        TensorShape::new(&[2, 3])?,
        &[4, 1],
        0,
        &[0, 1],
        NormalizedLayoutTransform::identity(2)?,
    )?;
    let source_bits = binary64_bits(&storage);

    // When: the selected direct route traverses only logical source coordinates.
    // Then: exact values occupy a fresh canonical destination allocation.
    match route {
        DestinationRoute::Binary32 => {
            let observed = convert_tensor::<f32>(&source)?;

            assert_eq!(observed.values(), [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
            assert_fresh_canonical(&source, &observed)?;
        }
        DestinationRoute::BFloat16 => {
            let observed = convert_tensor::<BFloat16>(&source)?;

            assert_eq!(
                bfloat16_bits(&observed),
                [0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0]
            );
            assert_fresh_canonical(&source, &observed)?;
        }
    }
    assert_eq!(binary64_bits(&storage), source_bits);
    Ok(())
}

#[test]
fn should_match_direct_rne_bits_when_both_destination_routes_execute() -> Result<(), Box<dyn Error>>
{
    // Given: binary64 values that discriminate fp32 ties and direct bf16 from double rounding.
    let binary32_source = Tensor::new(
        vec![
            f64::from_bits(0x3FF0_0000_0FFF_FFFF),
            f64::from_bits(0x3FF0_0000_1000_0000),
            f64::from_bits(0x3FF0_0000_1000_0001),
        ],
        TensorShape::new(&[3])?,
    )?;
    let bfloat16_source = Tensor::new(
        vec![
            f64::from_bits(0x3FF0_1000_0000_0000),
            f64::from_bits(0x3FF0_1000_0800_0000),
            f64::from_bits(0x3FF0_2FFF_F800_0000),
        ],
        TensorShape::new(&[3])?,
    )?;

    // When: tensor conversion applies each selected scalar route exactly once.
    let binary32 = convert_tensor::<f32>(&binary32_source.view()?)?;
    let bfloat16 = convert_tensor::<BFloat16>(&bfloat16_source.view()?)?;

    // Then: midpoint parity and both double-rounding discriminators match frozen direct bits.
    assert_eq!(
        binary32
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [0x3F80_0000, 0x3F80_0000, 0x3F80_0001]
    );
    assert_eq!(bfloat16_bits(&bfloat16), [0x3F80, 0x3F81, 0x3F81]);
    Ok(())
}

#[test]
fn should_preserve_shape_when_scalar_and_rank_eight_boundaries_are_converted()
-> Result<(), Box<dyn Error>> {
    // Given: admitted binary64 tensors at both rank boundaries.
    let scalar = Tensor::new(vec![1.0_f64], TensorShape::new(&[])?)?;
    let rank_eight = Tensor::new(vec![2.0_f64], TensorShape::new(&[1, 1, 1, 1, 1, 1, 1, 1])?)?;

    // When: both rank-generic direct routes convert the complete views.
    let scalar_result = convert_tensor::<f32>(&scalar.view()?)?;
    let rank_eight_result = convert_tensor::<BFloat16>(&rank_eight.view()?)?;

    // Then: exact boundary shapes and values survive in canonical storage.
    assert_eq!(scalar_result.shape().dimensions(), &[]);
    assert_eq!(scalar_result.values(), [1.0]);
    assert_eq!(rank_eight_result.shape(), rank_eight.shape());
    assert_eq!(bfloat16_bits(&rank_eight_result), [0x4000]);
    Ok(())
}

#[rstest]
#[case::binary32_source_nan(
    DestinationRoute::Binary32,
    0x7FF8_0000_0000_0001,
    ElementDataType::Binary64
)]
#[case::binary32_result_overflow(
    DestinationRoute::Binary32,
    0x47EF_FFFF_F000_0000,
    ElementDataType::Binary32
)]
#[case::bfloat16_source_infinity(
    DestinationRoute::BFloat16,
    0x7FF0_0000_0000_0000,
    ElementDataType::Binary64
)]
#[case::bfloat16_result_overflow(
    DestinationRoute::BFloat16,
    0x47EF_F000_0000_0000,
    ElementDataType::BFloat16
)]
fn should_expose_no_partial_result_when_late_value_requires_finite_refusal(
    #[case] route: DestinationRoute,
    #[case] late_source_bits: u64,
    #[case] refusal_data_type: ElementDataType,
) -> Result<(), Box<dyn Error>> {
    // Given: a binary64 source whose final element is nonfinite or rounds to nonfinite storage.
    let source = Tensor::new(
        vec![1.0_f64, 2.0, f64::from_bits(late_source_bits)],
        TensorShape::new(&[3])?,
    )?;
    let source_bits = binary64_bits(&source);

    // When: complete conversion reaches the late invalid element.
    let observed = match route {
        DestinationRoute::Binary32 => convert_tensor::<f32>(&source.view()?).map(|_| ()),
        DestinationRoute::BFloat16 => convert_tensor::<BFloat16>(&source.view()?).map(|_| ()),
    };

    // Then: refusal identifies its representation and leaves source storage unchanged.
    assert_eq!(
        observed,
        Err(TensorConversionError::NonFiniteValue {
            data_type: refusal_data_type,
        })
    );
    assert_eq!(binary64_bits(&source), source_bits);
    Ok(())
}

#[test]
fn should_keep_results_independent_when_repeated_conversions_are_observed()
-> Result<(), Box<dyn Error>> {
    // Given: one binary64 source admitted for repeated conversion.
    let source = Tensor::new(vec![1.0_f64, -2.0], TensorShape::new(&[2])?)?;

    // When: the same logical view is converted into binary32 twice.
    let first = convert_tensor::<f32>(&source.view()?)?;
    let second = convert_tensor::<f32>(&source.view()?)?;

    // Then: both outputs retain equal values but distinct allocation-root identities.
    assert_eq!(first.values(), second.values());
    assert_ne!(
        first.view()?.retained_storage_identity(),
        second.view()?.retained_storage_identity()
    );
    Ok(())
}

fn bfloat16_bits(tensor: &Tensor<BFloat16>) -> Vec<u16> {
    tensor
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn binary64_bits(tensor: &Tensor<f64>) -> Vec<u64> {
    tensor
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn assert_fresh_canonical<Destination: TensorElement>(
    source: &TensorView<'_, f64>,
    result: &Tensor<Destination>,
) -> Result<(), Box<dyn Error>> {
    let result_view = result.view()?;
    assert_eq!(
        result_view.view_class(),
        TensorViewClass::ContiguousZeroOffsetRowMajor
    );
    assert_eq!(result_view.storage_offset_elements(), 0);
    assert_eq!(result_view.storage_extent_elements(), 6);
    assert_eq!(result_view.shape().dimensions(), [2, 3]);
    assert_eq!(result_view.strides_elements(), [3, 1]);
    assert_eq!(result_view.axis_order(), [0, 1]);
    assert!(result_view.transform().is_identity());
    assert_ne!(
        source.retained_storage_identity(),
        result_view.retained_storage_identity()
    );
    Ok(())
}
