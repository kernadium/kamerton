//! Behavior tests for direct compute-storage conversion over admitted tensor views.

use std::convert::Infallible;
use std::error::Error;

use kamerton_contracts::v1::TensorShape;
use rstest::rstest;

use crate::data_type::{
    BFloat16, NormalizedLayoutTransform, Tensor, TensorElement, TensorView, TensorViewClass,
};

use super::super::{EducationalExecutionProfile, KernelStorage, OperatorError};
use super::dtype_conversion;

#[derive(Clone, Copy, Debug)]
enum ViewFixtureKind {
    Contiguous,
    Transposed,
    Offset,
    Strided,
}

#[derive(Clone, Copy, Debug)]
enum ConversionRoute {
    Binary32ToBinary32,
    Binary32ToBFloat16,
    BFloat16ToBFloat16,
}

struct ViewFixture<Element: TensorElement> {
    storage: Tensor<Element>,
    strides: [u64; 2],
    storage_offset: u64,
    axis_order: [u8; 2],
    transform_axes: [u8; 2],
    expected_class: TensorViewClass,
}

impl<Element: TensorElement> ViewFixture<Element> {
    fn view(&self) -> Result<TensorView<'_, Element>, Box<dyn Error>> {
        Ok(self.storage.admit_view(
            TensorShape::new(&[2, 3])?,
            &self.strides,
            self.storage_offset,
            &self.axis_order,
            NormalizedLayoutTransform::new(&self.transform_axes, &[1, 1])?,
        )?)
    }
}

#[rstest]
#[case::contiguous_fp32_to_fp32(ViewFixtureKind::Contiguous, ConversionRoute::Binary32ToBinary32)]
#[case::contiguous_fp32_to_bf16(ViewFixtureKind::Contiguous, ConversionRoute::Binary32ToBFloat16)]
#[case::contiguous_bf16_to_bf16(ViewFixtureKind::Contiguous, ConversionRoute::BFloat16ToBFloat16)]
#[case::transposed_fp32_to_fp32(ViewFixtureKind::Transposed, ConversionRoute::Binary32ToBinary32)]
#[case::transposed_fp32_to_bf16(ViewFixtureKind::Transposed, ConversionRoute::Binary32ToBFloat16)]
#[case::transposed_bf16_to_bf16(ViewFixtureKind::Transposed, ConversionRoute::BFloat16ToBFloat16)]
#[case::offset_fp32_to_fp32(ViewFixtureKind::Offset, ConversionRoute::Binary32ToBinary32)]
#[case::offset_fp32_to_bf16(ViewFixtureKind::Offset, ConversionRoute::Binary32ToBFloat16)]
#[case::offset_bf16_to_bf16(ViewFixtureKind::Offset, ConversionRoute::BFloat16ToBFloat16)]
#[case::strided_fp32_to_fp32(ViewFixtureKind::Strided, ConversionRoute::Binary32ToBinary32)]
#[case::strided_fp32_to_bf16(ViewFixtureKind::Strided, ConversionRoute::Binary32ToBFloat16)]
#[case::strided_bf16_to_bf16(ViewFixtureKind::Strided, ConversionRoute::BFloat16ToBFloat16)]
fn should_return_fresh_canonical_result_when_admitted_view_and_route_execute(
    #[case] fixture_kind: ViewFixtureKind,
    #[case] route: ConversionRoute,
) -> Result<(), Box<dyn Error>> {
    // Given: one admitted source descriptor and one exact source-to-destination route.
    let expected_bits = [0x3F80_u16, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0];

    // When: conversion directly traverses the source's logical element order.
    // Then: logical values occupy fresh canonical storage for the selected destination.
    match route {
        ConversionRoute::Binary32ToBinary32 => {
            let fixture = binary32_fixture(fixture_kind)?;
            let source = fixture.view()?;
            let observed = dtype_conversion::<f32, f32>(
                &source,
                EducationalExecutionProfile::Binary32Diagnostic,
            )?;

            assert_eq!(source.view_class(), fixture.expected_class);
            assert_eq!(observed.values(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            assert_fresh_canonical(&source, &observed)?;
        }
        ConversionRoute::Binary32ToBFloat16 => {
            let fixture = binary32_fixture(fixture_kind)?;
            let source = fixture.view()?;
            let observed = dtype_conversion::<f32, BFloat16>(
                &source,
                EducationalExecutionProfile::BFloat16Conformance,
            )?;

            assert_eq!(source.view_class(), fixture.expected_class);
            assert_eq!(bfloat16_bits(&observed), expected_bits);
            assert_canonical(&observed)?;
        }
        ConversionRoute::BFloat16ToBFloat16 => {
            let fixture = bfloat16_fixture(fixture_kind)?;
            let source = fixture.view()?;
            let observed = dtype_conversion::<BFloat16, BFloat16>(
                &source,
                EducationalExecutionProfile::BFloat16Conformance,
            )?;

            assert_eq!(source.view_class(), fixture.expected_class);
            assert_eq!(bfloat16_bits(&observed), expected_bits);
            assert_fresh_canonical(&source, &observed)?;
        }
    }
    Ok(())
}

#[test]
fn should_round_to_nearest_even_when_binary32_is_converted_to_bfloat16()
-> Result<(), Box<dyn Error>> {
    // Given: values immediately below and exactly on even and odd bfloat16 midpoints.
    let source = Tensor::new(
        vec![
            f32::from_bits(0x3F80_7FFF),
            f32::from_bits(0x3F80_8000),
            f32::from_bits(0x3F81_8000),
        ],
        TensorShape::new(&[3])?,
    )?;

    // When: the resolved bfloat16 route converts the complete source.
    let observed = dtype_conversion::<f32, BFloat16>(
        &source.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: direct round-to-nearest-ties-to-even bits are exact.
    assert_eq!(bfloat16_bits(&observed), [0x3F80, 0x3F80, 0x3F82]);
    Ok(())
}

#[test]
fn should_support_boundary_ranks_when_shape_is_scalar_or_rank_eight() -> Result<(), Box<dyn Error>>
{
    // Given: one rank-zero source and one rank-eight source at the TensorShape boundaries.
    let scalar = Tensor::new(vec![1.0_f32], TensorShape::new(&[])?)?;
    let rank_eight = Tensor::new(vec![2.0_f32], TensorShape::new(&[1, 1, 1, 1, 1, 1, 1, 1])?)?;

    // When: rank-generic conversion traverses both complete descriptors.
    let scalar_result = dtype_conversion::<f32, BFloat16>(
        &scalar.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;
    let rank_eight_result = dtype_conversion::<f32, f32>(
        &rank_eight.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: shape and values survive at both admitted rank boundaries.
    assert_eq!(scalar_result.shape().dimensions(), &[]);
    assert_eq!(bfloat16_bits(&scalar_result), [0x3F80]);
    assert_eq!(rank_eight_result.shape(), rank_eight.shape());
    assert_eq!(rank_eight_result.values(), [2.0]);
    Ok(())
}

#[test]
fn should_refuse_destination_before_source_when_both_routes_are_unsupported()
-> Result<(), Box<dyn Error>> {
    // Given: a nonfinite bfloat16 source and a destination type mismatched to the profile.
    let source = Tensor::new(vec![BFloat16::from_bits(0x7FC1)], TensorShape::new(&[1])?)?;

    // When: conversion validates destination authority before the source route or values.
    let observed = dtype_conversion::<BFloat16, BFloat16>(
        &source.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the stable destination refusal wins without traversing the nonfinite source.
    assert!(matches!(
        observed,
        Err(OperatorError::UnsupportedDestinationDType)
    ));
    Ok(())
}

#[test]
fn should_refuse_source_when_bfloat16_cannot_target_binary32() -> Result<(), Box<dyn Error>> {
    // Given: finite bfloat16 storage and the binary32 destination profile.
    let source = Tensor::new(vec![BFloat16::from_bits(0x3F80)], TensorShape::new(&[1])?)?;

    // When: conversion attempts the unadmitted bfloat16-to-binary32 route.
    let observed = dtype_conversion::<BFloat16, f32>(
        &source.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: typed source refusal prevents any destination result.
    assert!(matches!(
        observed,
        Err(OperatorError::UnsupportedSourceDType)
    ));
    Ok(())
}

#[test]
fn should_expose_no_partial_result_when_late_binary32_value_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: a binary32 source whose final element is nonfinite.
    let source = Tensor::new(vec![1.0_f32, 2.0, f32::NAN], TensorShape::new(&[3])?)?;
    let source_bits: Vec<u32> = source
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect();

    // When: equal-dtype conversion reaches the final invalid source value.
    let observed = dtype_conversion::<f32, f32>(
        &source.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: no partial tensor is published and the borrowed source remains exact.
    assert!(matches!(observed, Err(OperatorError::NonFiniteValue)));
    assert_eq!(
        source
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        source_bits
    );
    Ok(())
}

#[test]
fn should_expose_no_partial_result_when_late_binary32_value_overflows_bfloat16()
-> Result<(), Box<dyn Error>> {
    // Given: finite binary32 values whose final element rounds to bfloat16 infinity.
    let source = Tensor::new(vec![1.0_f32, 2.0, f32::MAX], TensorShape::new(&[3])?)?;
    let source_bits: Vec<u32> = source
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect();

    // When: bfloat16 conversion reaches the final overflowing destination store.
    let observed = dtype_conversion::<f32, BFloat16>(
        &source.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    );

    // Then: no partial tensor is published and source bits remain unchanged.
    assert!(matches!(observed, Err(OperatorError::NonFiniteValue)));
    assert_eq!(
        source
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        source_bits
    );
    Ok(())
}

fn binary32_fixture(fixture_kind: ViewFixtureKind) -> Result<ViewFixture<f32>, Box<dyn Error>> {
    build_fixture(
        fixture_kind,
        Ok::<_, Infallible>,
        Ok::<_, Infallible>(f32::NAN),
    )
}

fn bfloat16_fixture(
    fixture_kind: ViewFixtureKind,
) -> Result<ViewFixture<BFloat16>, Box<dyn Error>> {
    build_fixture(
        fixture_kind,
        <BFloat16 as KernelStorage>::store,
        Ok(BFloat16::from_bits(0x7FC1)),
    )
}

fn build_fixture<Element: TensorElement + Copy, ConversionError: Error + 'static>(
    fixture_kind: ViewFixtureKind,
    convert: impl Fn(f32) -> Result<Element, ConversionError>,
    sentinel: Result<Element, ConversionError>,
) -> Result<ViewFixture<Element>, Box<dyn Error>> {
    let logical_values = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let (physical_values, strides, storage_offset, axis_order, transform_axes, expected_class) =
        fixture_layout(fixture_kind, logical_values, convert, sentinel?)?;
    let storage_extent = u64::try_from(physical_values.len())?;
    Ok(ViewFixture {
        storage: Tensor::new(physical_values, TensorShape::new(&[storage_extent])?)?,
        strides,
        storage_offset,
        axis_order,
        transform_axes,
        expected_class,
    })
}

type FixtureLayout<Element> = (
    Vec<Element>,
    [u64; 2],
    u64,
    [u8; 2],
    [u8; 2],
    TensorViewClass,
);

fn fixture_layout<Element: Copy, ConversionError: Error + 'static>(
    fixture_kind: ViewFixtureKind,
    logical_values: [f32; 6],
    convert: impl Fn(f32) -> Result<Element, ConversionError>,
    sentinel: Element,
) -> Result<FixtureLayout<Element>, Box<dyn Error>> {
    let convert_all = |values: &[f32]| {
        values
            .iter()
            .copied()
            .map(&convert)
            .collect::<Result<Vec<_>, _>>()
    };
    Ok(match fixture_kind {
        ViewFixtureKind::Contiguous => (
            convert_all(&logical_values)?,
            [3, 1],
            0,
            [0, 1],
            [0, 1],
            TensorViewClass::ContiguousZeroOffsetRowMajor,
        ),
        ViewFixtureKind::Transposed => (
            convert_all(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0])?,
            [1, 2],
            0,
            [1, 0],
            [1, 0],
            TensorViewClass::TransposedOrPermutedZeroOffset,
        ),
        ViewFixtureKind::Offset => {
            let mut physical_values = vec![sentinel];
            physical_values.extend(convert_all(&logical_values)?);
            (
                physical_values,
                [3, 1],
                1,
                [0, 1],
                [0, 1],
                TensorViewClass::OffsetContiguous,
            )
        }
        ViewFixtureKind::Strided => {
            let logical = convert_all(&logical_values)?;
            (
                vec![
                    logical[0], logical[1], logical[2], sentinel, logical[3], logical[4],
                    logical[5],
                ],
                [4, 1],
                0,
                [0, 1],
                [0, 1],
                TensorViewClass::StridedNoncontiguous,
            )
        }
    })
}

fn bfloat16_bits(tensor: &Tensor<BFloat16>) -> Vec<u16> {
    tensor
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn assert_canonical<Element: TensorElement>(
    tensor: &Tensor<Element>,
) -> Result<(), Box<dyn Error>> {
    let view = tensor.view()?;
    assert_eq!(
        view.view_class(),
        TensorViewClass::ContiguousZeroOffsetRowMajor
    );
    assert_eq!(view.storage_offset_elements(), 0);
    assert_eq!(
        view.storage_extent_elements(),
        tensor.shape().element_count()
    );
    assert_eq!(view.shape().dimensions(), [2, 3]);
    assert_eq!(view.strides_elements(), [3, 1]);
    assert_eq!(view.axis_order(), [0, 1]);
    assert!(view.transform().is_identity());
    Ok(())
}

fn assert_fresh_canonical<Element: TensorElement>(
    source: &TensorView<'_, Element>,
    result: &Tensor<Element>,
) -> Result<(), Box<dyn Error>> {
    assert_canonical(result)?;
    assert_ne!(source.storage_identity(), result.view()?.storage_identity());
    Ok(())
}
