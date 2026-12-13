//! Behavior tests for complete LAYOUT-001 tensor-view admission.

use std::error::Error;

use rstest::rstest;

use super::{ElementDataType, NormalizedLayoutTransform, Tensor, TensorViewClass, TensorViewError};
use kamerton_contracts::v1::TensorShape;

#[derive(Clone, Copy, Debug)]
enum DescriptorMutation {
    RankLength,
    ZeroStride,
    DuplicateTransformAxis,
    DuplicateAxisOrder,
    ContradictoryAxisOrder,
    OutOfBounds,
    CheckedOverflow,
    Overlap,
}

#[rstest]
#[case::rank_length(DescriptorMutation::RankLength, TensorViewError::RankMismatch)]
#[case::zero_stride(DescriptorMutation::ZeroStride, TensorViewError::ZeroStride)]
#[case::duplicate_transform_axis(
    DescriptorMutation::DuplicateTransformAxis,
    TensorViewError::InvalidPermutation
)]
#[case::duplicate_axis_order(
    DescriptorMutation::DuplicateAxisOrder,
    TensorViewError::InvalidPermutation
)]
#[case::contradictory_axis_order(
    DescriptorMutation::ContradictoryAxisOrder,
    TensorViewError::AxisOrderMismatch
)]
#[case::out_of_bounds(DescriptorMutation::OutOfBounds, TensorViewError::OutOfBounds)]
#[case::checked_overflow(DescriptorMutation::CheckedOverflow, TensorViewError::ExtentOverflow)]
#[case::overlap(DescriptorMutation::Overlap, TensorViewError::OverlappingElements)]
fn should_reject_when_essential_descriptor_field_is_mutated(
    #[case] mutation: DescriptorMutation,
    #[case] expected: TensorViewError,
) -> Result<(), Box<dyn Error>> {
    // Given: one isolated mutation of an otherwise valid complete rank-two descriptor.
    let storage = Tensor::new(vec![1.0_f32, 2.0, 3.0, 4.0], TensorShape::new(&[4])?)?;
    let shape = TensorShape::new(&[2, 2])?;
    let identity = || NormalizedLayoutTransform::identity(2);

    // When: admission authenticates rank, layout provenance, bounds, arithmetic, and aliasing.
    let observed = match mutation {
        DescriptorMutation::RankLength => storage
            .admit_view(shape, &[2], 0, &[0, 1], identity()?)
            .map(|_| ()),
        DescriptorMutation::ZeroStride => storage
            .admit_view(shape, &[2, 0], 0, &[0, 1], identity()?)
            .map(|_| ()),
        DescriptorMutation::DuplicateTransformAxis => {
            NormalizedLayoutTransform::new(&[0, 0], &[1, 1]).map(|_| ())
        }
        DescriptorMutation::DuplicateAxisOrder => storage
            .admit_view(shape, &[2, 1], 0, &[0, 0], identity()?)
            .map(|_| ()),
        DescriptorMutation::ContradictoryAxisOrder => storage
            .admit_view(shape, &[2, 1], 0, &[1, 0], identity()?)
            .map(|_| ()),
        DescriptorMutation::OutOfBounds => storage
            .admit_view(shape, &[2, 1], 1, &[0, 1], identity()?)
            .map(|_| ()),
        DescriptorMutation::CheckedOverflow => storage
            .admit_view(shape, &[u64::MAX, 1], 0, &[0, 1], identity()?)
            .map(|_| ()),
        DescriptorMutation::Overlap => storage
            .admit_view(shape, &[1, 1], 0, &[0, 1], identity()?)
            .map(|_| ()),
    };

    // Then: the exact malformed descriptor category is refused before a view becomes observable.
    assert_eq!(observed, Err(expected));
    Ok(())
}

#[test]
fn should_admit_complete_rank_zero_descriptor_when_storage_is_scalar() -> Result<(), Box<dyn Error>>
{
    // Given: scalar storage and all nine rank-zero LAYOUT-001 descriptor fields.
    let storage = Tensor::new(vec![42_u32], TensorShape::new(&[])?)?;

    // When: the empty-dimensional logical tensor is admitted.
    let observed = storage.admit_view(
        TensorShape::new(&[])?,
        &[],
        0,
        &[],
        NormalizedLayoutTransform::identity(0)?,
    )?;

    // Then: it denotes exactly one uint32 element with a complete canonical descriptor.
    assert_eq!(observed.shape().rank(), 0);
    assert!(observed.shape().dimensions().is_empty());
    assert!(observed.strides_elements().is_empty());
    assert_eq!(observed.storage_offset_elements(), 0);
    assert_eq!(observed.storage_extent_elements(), 1);
    assert!(observed.axis_order().is_empty());
    assert!(
        observed
            .transform()
            .source_axis_for_logical_axis()
            .is_empty()
    );
    assert!(observed.transform().step_elements().is_empty());
    assert_eq!(observed.element_data_type(), ElementDataType::Unsigned32);
    assert_eq!(
        observed.view_class(),
        TensorViewClass::ContiguousZeroOffsetRowMajor
    );
    assert_eq!(observed.value_at(&[])?, &42_u32);
    Ok(())
}

#[test]
fn should_preserve_allocation_root_identity_when_views_use_distinct_nonzero_offsets()
-> Result<(), Box<dyn Error>> {
    // Given: one owned allocation and two overlapping logical views rooted at distinct offsets.
    let storage = Tensor::new(
        vec![10_u32, 20_u32, 30_u32, 40_u32, 50_u32],
        TensorShape::new(&[5])?,
    )?;
    let identity = || NormalizedLayoutTransform::identity(1);

    // When: both descriptors are admitted through the allocation owner.
    let earlier = storage.admit_view(TensorShape::new(&[3])?, &[1], 1, &[0], identity()?)?;
    let later = storage.admit_view(TensorShape::new(&[2])?, &[1], 2, &[0], identity()?)?;

    // Then: offsets remain root-relative and both views identify the same complete allocation.
    assert_eq!(earlier.storage_offset_elements(), 1);
    assert_eq!(later.storage_offset_elements(), 2);
    assert_eq!(earlier.storage_extent_elements(), 5);
    assert_eq!(later.storage_extent_elements(), 5);
    assert_eq!(earlier.storage_identity(), later.storage_identity());
    assert_eq!(earlier.value_at(&[1])?, &30_u32);
    assert_eq!(later.value_at(&[0])?, &30_u32);
    Ok(())
}

#[test]
fn should_distinguish_allocation_root_identity_when_tensors_are_separately_owned()
-> Result<(), Box<dyn Error>> {
    // Given: two independently owned tensors with identical values and shapes.
    let first = Tensor::new(vec![10_u32, 20_u32], TensorShape::new(&[2])?)?;
    let second = Tensor::new(vec![10_u32, 20_u32], TensorShape::new(&[2])?)?;

    // When: each allocation owner lends its canonical view.
    let first_view = first.view()?;
    let second_view = second.view()?;

    // Then: equal contents cannot collapse distinct allocation-root identities.
    assert_ne!(
        first_view.storage_identity(),
        second_view.storage_identity()
    );
    Ok(())
}

#[test]
fn should_distinguish_allocation_root_identity_when_tensor_is_cloned() -> Result<(), Box<dyn Error>>
{
    // Given: one owned tensor whose values and shape are cloneable.
    let original = Tensor::new(vec![10_u32, 20_u32], TensorShape::new(&[2])?)?;

    // When: cloning creates a second independently owned allocation.
    let cloned = original.clone();

    // Then: contents agree while the allocation-root identities remain distinct.
    assert_eq!(cloned.values(), original.values());
    assert_eq!(cloned.shape(), original.shape());
    assert_ne!(
        cloned.view()?.storage_identity(),
        original.view()?.storage_identity()
    );
    Ok(())
}

#[test]
fn should_produce_exact_complete_descriptor_when_rank_two_is_transposed()
-> Result<(), Box<dyn Error>> {
    // Given: one canonical rank-two allocation with distinct logical values.
    let storage = Tensor::new(vec![1_u32, 2, 3, 4, 5, 6], TensorShape::new(&[2, 3])?)?;
    let source = storage.view()?;

    // When: the rank-two convenience transform exchanges its logical axes.
    let observed = source.transpose_rank_two()?;

    // Then: every descriptor field, logical address, class, and allocation identity is exact.
    assert_rank_two_transpose(
        &observed,
        &source,
        ExpectedRankTwoTranspose {
            shape: [3, 2],
            strides: [1, 3],
            offset: 0,
            view_class: TensorViewClass::TransposedOrPermutedZeroOffset,
        },
    );
    assert_eq!(observed.value_at(&[0, 1])?, &4_u32);
    assert_eq!(observed.value_at(&[2, 0])?, &3_u32);
    Ok(())
}

struct ExpectedRankTwoTranspose {
    shape: [u64; 2],
    strides: [u64; 2],
    offset: u64,
    view_class: TensorViewClass,
}

fn assert_rank_two_transpose(
    observed: &crate::data_type::TensorView<'_, u32>,
    source: &crate::data_type::TensorView<'_, u32>,
    expected: ExpectedRankTwoTranspose,
) {
    assert_eq!(observed.shape().dimensions(), expected.shape);
    assert_eq!(observed.strides_elements(), expected.strides);
    assert_eq!(observed.storage_offset_elements(), expected.offset);
    assert_eq!(observed.storage_extent_elements(), 6);
    assert_eq!(observed.axis_order(), [1, 0]);
    assert_eq!(observed.transform().source_axis_for_logical_axis(), [1, 0]);
    assert_eq!(observed.transform().step_elements(), [1, 1]);
    assert_eq!(observed.view_class(), expected.view_class);
    assert_eq!(observed.storage_identity(), source.storage_identity());
}

fn admit_offset_strided_rank_two(
    storage: &Tensor<u32>,
) -> Result<crate::data_type::TensorView<'_, u32>, Box<dyn Error>> {
    Ok(storage.admit_view(
        TensorShape::new(&[2, 2])?,
        &[3, 1],
        1,
        &[0, 1],
        NormalizedLayoutTransform::identity(2)?,
    )?)
}

#[test]
fn should_compose_descriptor_when_offset_strided_rank_two_is_transposed()
-> Result<(), Box<dyn Error>> {
    // Given: one offset-strided rank-two view over a larger allocation.
    let storage = Tensor::new(vec![99_u32, 1, 2, 99, 3, 4], TensorShape::new(&[6])?)?;
    let source = admit_offset_strided_rank_two(&storage)?;

    // When: transpose composes with the existing root-relative descriptor.
    let observed = source.transpose_rank_two()?;

    // Then: offset, extent, strides, transform, class, identity, and logical values compose.
    assert_rank_two_transpose(
        &observed,
        &source,
        ExpectedRankTwoTranspose {
            shape: [2, 2],
            strides: [1, 3],
            offset: 1,
            view_class: TensorViewClass::StridedNoncontiguous,
        },
    );
    assert_eq!(observed.value_at(&[0, 1])?, &3_u32);
    assert_eq!(observed.value_at(&[1, 0])?, &2_u32);
    Ok(())
}

#[test]
fn should_restore_complete_descriptor_when_rank_two_is_transposed_twice()
-> Result<(), Box<dyn Error>> {
    // Given: an admitted offset-strided rank-two source descriptor.
    let storage = Tensor::new(vec![99_u32, 1, 2, 99, 3, 4], TensorShape::new(&[6])?)?;
    let source = admit_offset_strided_rank_two(&storage)?;

    // When: the same rank-two transform is applied twice.
    let observed = source.transpose_rank_two()?.transpose_rank_two()?;

    // Then: the complete source descriptor and every logical address are restored exactly.
    assert_eq!(observed.shape(), source.shape());
    assert_eq!(observed.strides_elements(), source.strides_elements());
    assert_eq!(
        observed.storage_offset_elements(),
        source.storage_offset_elements()
    );
    assert_eq!(
        observed.storage_extent_elements(),
        source.storage_extent_elements()
    );
    assert_eq!(observed.axis_order(), source.axis_order());
    assert_eq!(observed.transform(), source.transform());
    assert_eq!(observed.view_class(), source.view_class());
    assert_eq!(observed.storage_identity(), source.storage_identity());
    for row_index in 0..2 {
        for column_index in 0..2 {
            assert_eq!(
                observed.value_at(&[row_index, column_index])?,
                source.value_at(&[row_index, column_index])?
            );
        }
    }
    Ok(())
}

#[test]
fn should_refuse_rank_two_transpose_when_source_is_rank_one() -> Result<(), Box<dyn Error>> {
    // Given: a canonical rank-one tensor view with no nonidentity axis permutation.
    let storage = Tensor::new(vec![1_u32, 2, 3], TensorShape::new(&[3])?)?;
    let source = storage.view()?;

    // When: the rank-two-only transform is requested.
    let observed = source.transpose_rank_two();

    // Then: the operation refuses the rank without publishing a descriptor.
    assert!(matches!(observed, Err(TensorViewError::RankMismatch)));
    Ok(())
}
