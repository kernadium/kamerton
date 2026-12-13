//! Independent direct-view fixtures for CubeCL dtype-conversion tests.

use half::bf16;
use kamerton_contracts::v1::TensorShape;

use super::super::{DTypeConversionResult, DTypeConversionViewClass};

#[derive(Clone, Copy, Debug)]
pub(super) enum ViewFixtureKind {
    Contiguous,
    Transposed,
    Offset,
    Strided,
}

pub(super) struct ViewFixture {
    pub(super) values: Vec<f32>,
    pub(super) strides: [u64; 2],
    pub(super) offset: u64,
    pub(super) view_class: DTypeConversionViewClass,
}

pub(super) struct FixtureObservation<'fixture> {
    pub(super) shape: &'fixture TensorShape,
    pub(super) source: &'fixture [f32],
    pub(super) source_bits: &'fixture [u32],
    pub(super) bfloat16_source: &'fixture [bf16],
    pub(super) bfloat16_source_bits: &'fixture [u16],
    pub(super) binary32: &'fixture DTypeConversionResult,
    pub(super) converted: &'fixture DTypeConversionResult,
    pub(super) copied: &'fixture DTypeConversionResult,
}

pub(super) fn fixture(kind: ViewFixtureKind) -> ViewFixture {
    let logical = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    match kind {
        ViewFixtureKind::Contiguous => ViewFixture {
            values: logical.to_vec(),
            strides: [3, 1],
            offset: 0,
            view_class: DTypeConversionViewClass::ContiguousZeroOffsetRowMajor,
        },
        ViewFixtureKind::Transposed => ViewFixture {
            values: vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
            strides: [1, 2],
            offset: 0,
            view_class: DTypeConversionViewClass::TransposedOrPermutedZeroOffset,
        },
        ViewFixtureKind::Offset => ViewFixture {
            values: vec![f32::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            strides: [3, 1],
            offset: 1,
            view_class: DTypeConversionViewClass::OffsetContiguous,
        },
        ViewFixtureKind::Strided => ViewFixture {
            values: vec![1.0, 2.0, 3.0, f32::NAN, 4.0, 5.0, 6.0],
            strides: [4, 1],
            offset: 0,
            view_class: DTypeConversionViewClass::StridedNoncontiguous,
        },
    }
}

pub(super) fn canonical_strides(dimensions: &[u64]) -> Vec<u64> {
    let mut strides = vec![0; dimensions.len()];
    let mut next_stride = 1_u64;
    for axis in (0..dimensions.len()).rev() {
        strides[axis] = next_stride;
        next_stride *= dimensions[axis];
    }
    strides
}

pub(super) fn assert_fixture_result(kind: ViewFixtureKind, observed: &FixtureObservation<'_>) {
    let expected_fp32 = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let expected_bf16 = [0x3F80_u16, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0];
    assert_eq!(
        observed.binary32.shape(),
        observed.shape,
        "{kind:?}:fp32 shape"
    );
    assert_eq!(
        observed.converted.shape(),
        observed.shape,
        "{kind:?}:converted shape"
    );
    assert_eq!(
        observed.copied.shape(),
        observed.shape,
        "{kind:?}:copied shape"
    );
    assert!(!core::ptr::eq(observed.binary32.shape(), observed.shape));
    assert!(!core::ptr::eq(observed.converted.shape(), observed.shape));
    assert!(!core::ptr::eq(observed.copied.shape(), observed.shape));
    let fp32_values =
        kamerton_device_support::test_support::dtype_values_binary32(observed.binary32.values());
    let converted_values =
        kamerton_device_support::test_support::dtype_values_bfloat16(observed.converted.values());
    let copied_values =
        kamerton_device_support::test_support::dtype_values_bfloat16(observed.copied.values());
    assert_eq!(
        fp32_values,
        Some(expected_fp32.as_slice()),
        "{kind:?}:fp32 values"
    );
    assert_eq!(
        converted_values.map(bits),
        Some(expected_bf16.to_vec()),
        "{kind:?}:converted"
    );
    assert_eq!(
        copied_values.map(bits),
        Some(expected_bf16.to_vec()),
        "{kind:?}:copied"
    );
    assert!(fp32_values.is_some_and(|values| values.as_ptr() != observed.source.as_ptr()));
    assert!(converted_values.is_some_and(|values| {
        values.as_ptr().cast::<u8>() != observed.source.as_ptr().cast::<u8>()
    }));
    assert!(
        copied_values.is_some_and(|values| values.as_ptr() != observed.bfloat16_source.as_ptr())
    );
    assert_eq!(
        observed
            .source
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        observed.source_bits,
        "{kind:?}:fp32 source"
    );
    assert_eq!(
        observed
            .bfloat16_source
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        observed.bfloat16_source_bits,
        "{kind:?}:bf16 source"
    );
}

fn bits(values: &[bf16]) -> Vec<u16> {
    values.iter().map(|value| value.to_bits()).collect()
}
