//! Small tensor constructors shared only by graph-kernel tests.

use std::error::Error;

use crate::data_type::{BFloat16, NormalizedLayoutTransform, Tensor, TensorView, TensorViewClass};
use crate::engine::ActivationCache;
use kamerton_contracts::v1::TensorShape;

use super::{
    ActivationCacheInvocation, DenseBackwardResult, DenseForwardResult,
    EducationalExecutionProfile, KernelStorage, OperatorError, dense_backward, dense_forward,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ViewFixtureKind {
    Contiguous,
    Transposed,
    Offset,
    Strided,
}

pub(super) struct Binary32ViewFixture {
    storage: Tensor<f32>,
    dimensions: Vec<u64>,
    strides: Vec<u64>,
    storage_offset: u64,
    axis_order: Vec<u8>,
    transform_axes: Vec<u8>,
    expected_class: TensorViewClass,
}

pub(super) struct Unsigned32ViewFixture {
    storage: Tensor<u32>,
    dimensions: Vec<u64>,
    stride: u64,
    storage_offset: u64,
    expected_class: TensorViewClass,
}

impl Unsigned32ViewFixture {
    pub(super) fn view(&self) -> Result<TensorView<'_, u32>, Box<dyn Error>> {
        Ok(self.storage.admit_view(
            TensorShape::new(&self.dimensions)?,
            &[self.stride],
            self.storage_offset,
            &[0],
            NormalizedLayoutTransform::identity(1)?,
        )?)
    }

    pub(super) const fn expected_class(&self) -> TensorViewClass {
        self.expected_class
    }
}

impl Binary32ViewFixture {
    pub(super) fn view(&self) -> Result<TensorView<'_, f32>, Box<dyn Error>> {
        let rank = self.dimensions.len();
        Ok(self.storage.admit_view(
            TensorShape::new(&self.dimensions)?,
            &self.strides,
            self.storage_offset,
            &self.axis_order,
            NormalizedLayoutTransform::new(&self.transform_axes, &vec![1; rank])?,
        )?)
    }

    pub(super) const fn expected_class(&self) -> TensorViewClass {
        self.expected_class
    }
}

pub(super) fn binary32(values: &[f32], dimensions: &[u64]) -> Result<Tensor<f32>, Box<dyn Error>> {
    Ok(Tensor::new(values.to_vec(), TensorShape::new(dimensions)?)?)
}

pub(super) fn unsigned32(
    values: &[u32],
    dimensions: &[u64],
) -> Result<Tensor<u32>, Box<dyn Error>> {
    Ok(Tensor::new(values.to_vec(), TensorShape::new(dimensions)?)?)
}

pub(super) fn invocation<'cache>(
    activation_cache: &'cache mut ActivationCache,
    parameter_generation_id: &'cache str,
    batch_identity: &'cache str,
    invocation_identity: &'cache str,
) -> ActivationCacheInvocation<'cache, ActivationCache> {
    ActivationCacheInvocation::new(
        activation_cache,
        parameter_generation_id,
        batch_identity,
        invocation_identity,
    )
}

pub(super) fn record_dense_cache(
    activation_cache: &mut ActivationCache,
    parameter_generation_id: &str,
    batch_identity: &str,
    invocation_identity: &str,
    input: &TensorView<'_, f32>,
    weight: &TensorView<'_, f32>,
    bias: &TensorView<'_, f32>,
) -> Result<DenseForwardResult<f32>, OperatorError> {
    dense_forward(
        input,
        weight,
        bias,
        invocation(
            activation_cache,
            parameter_generation_id,
            batch_identity,
            invocation_identity,
        ),
        EducationalExecutionProfile::Binary32Diagnostic,
    )
}

pub(super) fn consume_dense_cache(
    activation_cache: &mut ActivationCache,
    parameter_generation_id: &str,
    batch_identity: &str,
    invocation_identity: &str,
    input: &TensorView<'_, f32>,
    weight: &TensorView<'_, f32>,
    result_gradient: &TensorView<'_, f32>,
) -> Result<DenseBackwardResult<f32>, OperatorError> {
    dense_backward(
        input,
        weight,
        result_gradient,
        invocation(
            activation_cache,
            parameter_generation_id,
            batch_identity,
            invocation_identity,
        ),
        EducationalExecutionProfile::Binary32Diagnostic,
    )
}

pub(super) fn bfloat16(
    values: &[f32],
    dimensions: &[u64],
) -> Result<Tensor<BFloat16>, Box<dyn Error>> {
    let values = values
        .iter()
        .copied()
        .map(<BFloat16 as KernelStorage>::store)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Tensor::new(values, TensorShape::new(dimensions)?)?)
}

pub(super) fn bfloat16_bits(
    bits: &[u16],
    dimensions: &[u64],
) -> Result<Tensor<BFloat16>, Box<dyn Error>> {
    let values = bits.iter().copied().map(BFloat16::from_bits).collect();
    Ok(Tensor::new(values, TensorShape::new(dimensions)?)?)
}

pub(super) fn retained_bfloat16_bits(tensor: &Tensor<BFloat16>) -> Vec<u16> {
    tensor
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

pub(super) fn rank_two_view_fixture(
    logical_values: &[f32],
    dimensions: [u64; 2],
    fixture_kind: ViewFixtureKind,
) -> Result<Binary32ViewFixture, Box<dyn Error>> {
    let [rows, columns] = dimensions;
    let logical_element_count =
        usize::try_from(rows.checked_mul(columns).ok_or("extent overflow")?)?;
    if logical_values.len() != logical_element_count {
        return Err("logical fixture extent differs from its shape".into());
    }
    let (storage_values, strides, storage_offset, axis_order, transform_axes, expected_class) =
        match fixture_kind {
            ViewFixtureKind::Contiguous => (
                logical_values.to_vec(),
                vec![columns, 1],
                0,
                vec![0, 1],
                vec![0, 1],
                TensorViewClass::ContiguousZeroOffsetRowMajor,
            ),
            ViewFixtureKind::Transposed => {
                let physical_values = transposed_rank_two_values(
                    logical_values,
                    rows,
                    columns,
                    logical_element_count,
                )?;
                let axis_order = if rows > 1 { vec![1, 0] } else { vec![0, 1] };
                (
                    physical_values,
                    vec![1, rows],
                    0,
                    axis_order,
                    vec![1, 0],
                    TensorViewClass::TransposedOrPermutedZeroOffset,
                )
            }
            ViewFixtureKind::Offset => {
                let mut physical_values = vec![99.0];
                physical_values.extend_from_slice(logical_values);
                (
                    physical_values,
                    vec![columns, 1],
                    1,
                    vec![0, 1],
                    vec![0, 1],
                    TensorViewClass::OffsetContiguous,
                )
            }
            ViewFixtureKind::Strided => {
                let row_stride = columns.checked_add(1).ok_or("stride overflow")?;
                let physical_values =
                    strided_rank_two_values(logical_values, rows, columns, row_stride)?;
                (
                    physical_values,
                    vec![row_stride, 1],
                    0,
                    vec![0, 1],
                    vec![0, 1],
                    TensorViewClass::StridedNoncontiguous,
                )
            }
        };
    let storage_extent = u64::try_from(storage_values.len())?;
    Ok(Binary32ViewFixture {
        storage: binary32(&storage_values, &[storage_extent])?,
        dimensions: dimensions.to_vec(),
        strides,
        storage_offset,
        axis_order,
        transform_axes,
        expected_class,
    })
}

fn transposed_rank_two_values(
    logical_values: &[f32],
    rows: u64,
    columns: u64,
    logical_element_count: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut physical_values = vec![0.0; logical_element_count];
    for row_index in 0..rows {
        for column_index in 0..columns {
            let logical_index = usize::try_from(row_index * columns + column_index)?;
            let physical_index = usize::try_from(column_index * rows + row_index)?;
            physical_values[physical_index] = logical_values[logical_index];
        }
    }
    Ok(physical_values)
}

fn strided_rank_two_values(
    logical_values: &[f32],
    rows: u64,
    columns: u64,
    row_stride: u64,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let storage_extent = (rows - 1)
        .checked_mul(row_stride)
        .and_then(|prefix| prefix.checked_add(columns))
        .ok_or("extent overflow")?;
    let mut physical_values = vec![99.0; usize::try_from(storage_extent)?];
    for row_index in 0..rows {
        for column_index in 0..columns {
            let logical_index = usize::try_from(row_index * columns + column_index)?;
            let physical_index = usize::try_from(row_index * row_stride + column_index)?;
            physical_values[physical_index] = logical_values[logical_index];
        }
    }
    Ok(physical_values)
}

pub(super) fn rank_one_view_fixture(
    logical_values: &[f32],
    fixture_kind: ViewFixtureKind,
) -> Result<Binary32ViewFixture, Box<dyn Error>> {
    let logical_extent = u64::try_from(logical_values.len())?;
    let (storage_values, stride, storage_offset, expected_class) =
        rank_one_storage(logical_values, 99.0, fixture_kind)?;
    let storage_extent = u64::try_from(storage_values.len())?;
    Ok(Binary32ViewFixture {
        storage: binary32(&storage_values, &[storage_extent])?,
        dimensions: vec![logical_extent],
        strides: vec![stride],
        storage_offset,
        axis_order: vec![0],
        transform_axes: vec![0],
        expected_class,
    })
}

pub(super) fn rank_one_unsigned32_view_fixture(
    logical_values: &[u32],
    fixture_kind: ViewFixtureKind,
) -> Result<Unsigned32ViewFixture, Box<dyn Error>> {
    let logical_extent = u64::try_from(logical_values.len())?;
    let (storage_values, stride, storage_offset, expected_class) =
        rank_one_storage(logical_values, u32::MAX, fixture_kind)?;
    let storage_extent = u64::try_from(storage_values.len())?;
    Ok(Unsigned32ViewFixture {
        storage: unsigned32(&storage_values, &[storage_extent])?,
        dimensions: vec![logical_extent],
        stride,
        storage_offset,
        expected_class,
    })
}

/// The storage values, stride, storage offset and admitted view class of one rank-one fixture.
type RankOneStorage<Element> = (Vec<Element>, u64, u64, TensorViewClass);

/// Lays out rank-one logical values for one view kind: the storage values, the stride, the
/// storage offset and the view class that kind must admit. `padding` fills every storage element
/// the view does not address.
fn rank_one_storage<Element: Copy>(
    logical_values: &[Element],
    padding: Element,
    fixture_kind: ViewFixtureKind,
) -> Result<RankOneStorage<Element>, Box<dyn Error>> {
    let logical_extent = u64::try_from(logical_values.len())?;
    Ok(match fixture_kind {
        ViewFixtureKind::Contiguous => (
            logical_values.to_vec(),
            1,
            0,
            TensorViewClass::ContiguousZeroOffsetRowMajor,
        ),
        ViewFixtureKind::Offset => {
            let mut physical_values = vec![padding];
            physical_values.extend_from_slice(logical_values);
            (physical_values, 1, 1, TensorViewClass::OffsetContiguous)
        }
        ViewFixtureKind::Strided => {
            let storage_extent = logical_extent
                .checked_mul(2)
                .and_then(|extent| extent.checked_sub(1))
                .ok_or("extent overflow")?;
            let mut physical_values = vec![padding; usize::try_from(storage_extent)?];
            for (logical_index, value) in logical_values.iter().copied().enumerate() {
                physical_values[logical_index * 2] = value;
            }
            (physical_values, 2, 0, TensorViewClass::StridedNoncontiguous)
        }
        ViewFixtureKind::Transposed => {
            return Err("rank-one tensors have no nonidentity axis permutation".into());
        }
    })
}

pub(super) fn assert_fresh_outputs(
    outputs: &[&Tensor<f32>],
    inputs: &[&TensorView<'_, f32>],
) -> Result<(), Box<dyn Error>> {
    for output in outputs {
        let output_view = output.view()?;
        assert_eq!(
            output_view.view_class(),
            TensorViewClass::ContiguousZeroOffsetRowMajor
        );
        assert_eq!(
            output_view.storage_extent_elements(),
            output_view.shape().element_count()
        );
        for input in inputs {
            assert_ne!(output_view.storage_identity(), input.storage_identity());
        }
    }
    for first_output_index in 0..outputs.len() {
        for second_output_index in (first_output_index + 1)..outputs.len() {
            assert_ne!(
                outputs[first_output_index].view()?.storage_identity(),
                outputs[second_output_index].view()?.storage_identity()
            );
        }
    }
    Ok(())
}
