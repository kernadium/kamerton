//! Behavior tests for scalar matrix-multiplication numerical and layout boundaries.

use std::error::Error;

use rstest::rstest;

use super::super::{EducationalExecutionProfile, KernelStorage, OperatorError};
use super::matrix_multiplication;
use crate::data_type::{
    BFloat16, ElementDataType, NormalizedLayoutTransform, Tensor, TensorView, TensorViewClass,
};
use crate::kernels::matrix_multiplication::checked_result_storage;
use kamerton_contracts::v1::TensorShape;

#[derive(Clone, Copy, Debug)]
enum OperandRole {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug)]
enum ViewFixtureKind {
    Contiguous,
    Transposed,
    Offset,
    Strided,
}

struct OperandFixture {
    storage: Tensor<f32>,
    dimensions: [u64; 2],
    strides: [u64; 2],
    offset: u64,
    axis_order: [u8; 2],
    transform_axes: [u8; 2],
    expected_class: TensorViewClass,
}

struct OperandFixtureDefinition {
    storage_values: Vec<f32>,
    dimensions: [u64; 2],
    strides: [u64; 2],
    offset: u64,
    axis_order: [u8; 2],
    transform_axes: [u8; 2],
    expected_class: TensorViewClass,
}

impl OperandFixture {
    fn view(&self) -> Result<TensorView<'_, f32>, Box<dyn Error>> {
        Ok(self.storage.admit_view(
            TensorShape::new(&self.dimensions)?,
            &self.strides,
            self.offset,
            &self.axis_order,
            NormalizedLayoutTransform::new(&self.transform_axes, &[1, 1])?,
        )?)
    }
}

#[rstest]
#[case::left_contiguous(OperandRole::Left, ViewFixtureKind::Contiguous)]
#[case::left_transposed(OperandRole::Left, ViewFixtureKind::Transposed)]
#[case::left_offset(OperandRole::Left, ViewFixtureKind::Offset)]
#[case::left_strided(OperandRole::Left, ViewFixtureKind::Strided)]
#[case::right_contiguous(OperandRole::Right, ViewFixtureKind::Contiguous)]
#[case::right_transposed(OperandRole::Right, ViewFixtureKind::Transposed)]
#[case::right_offset(OperandRole::Right, ViewFixtureKind::Offset)]
#[case::right_strided(OperandRole::Right, ViewFixtureKind::Strided)]
fn should_execute_directly_when_each_view_class_occupies_each_operand_role(
    #[case] role: OperandRole,
    #[case] fixture_kind: ViewFixtureKind,
) -> Result<(), Box<dyn Error>> {
    // Given: the targeted one of four closed view classes in the targeted matrix operand role.
    let left_fixture = fixture(
        OperandRole::Left,
        if matches!(role, OperandRole::Left) {
            fixture_kind
        } else {
            ViewFixtureKind::Contiguous
        },
    )?;
    let right_fixture = fixture(
        OperandRole::Right,
        if matches!(role, OperandRole::Right) {
            fixture_kind
        } else {
            ViewFixtureKind::Contiguous
        },
    )?;
    let left = left_fixture.view()?;
    let right = right_fixture.view()?;

    // When: the stride-aware scalar route addresses both operands without materialization.
    let observed = matrix_multiplication(
        &left,
        &right,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: logical values, exact descriptors, direct disposition, and fresh dtype agree.
    assert_eq!(observed.result().values(), [58.0_f32, 64.0, 139.0, 154.0]);
    assert_eq!(observed.left_view_class(), left_fixture.expected_class);
    assert_eq!(observed.right_view_class(), right_fixture.expected_class);
    assert_eq!(left.element_data_type(), ElementDataType::Binary32);
    assert_eq!(right.element_data_type(), ElementDataType::Binary32);
    assert_eq!(
        observed.result().element_data_type(),
        ElementDataType::Binary32
    );
    assert_eq!(observed.execution_disposition(), "direct_execution");
    assert_eq!(observed.materialization_record_count(), 0);
    let result_view = observed.result().view()?;
    assert_eq!(result_view.storage_extent_elements(), 4);
    assert_ne!(left.storage_identity(), result_view.storage_identity());
    assert_ne!(right.storage_identity(), result_view.storage_identity());
    Ok(())
}

#[test]
fn should_multiply_when_contiguous_binary32_shapes_match() -> Result<(), Box<dyn Error>> {
    // Given: compatible canonical row-major binary32 matrix views.
    let left = Tensor::new(
        vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
        TensorShape::new(&[2, 3])?,
    )?;
    let right = Tensor::new(
        vec![7.0_f32, 8.0, 9.0, 10.0, 11.0, 12.0],
        TensorShape::new(&[3, 2])?,
    )?;

    // When: the resolved fp32 profile reaches the scalar matrix kernel.
    let observed = matrix_multiplication(
        &left.view()?,
        &right.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: independent hand-expanded dot products are retained in a fresh result.
    assert_eq!(observed.result().values(), [58.0_f32, 64.0, 139.0, 154.0]);
    assert_eq!(
        observed.result().element_data_type(),
        ElementDataType::Binary32
    );
    assert_ne!(
        left.view()?.storage_identity(),
        observed.result().view()?.storage_identity()
    );
    assert_ne!(
        right.view()?.storage_identity(),
        observed.result().view()?.storage_identity()
    );
    Ok(())
}

#[test]
fn should_accumulate_in_binary32_when_bfloat16_result_is_stored() -> Result<(), Box<dyn Error>> {
    // Given: retained bfloat16 operands separating final-only storage from per-add rounding.
    let left = Tensor::new(bits(&[0xBDF7, 0xBE75, 0x3DE4]), TensorShape::new(&[1, 3])?)?;
    let right = Tensor::new(bits(&[0x4014, 0xBFB7, 0xBF5C]), TensorShape::new(&[3, 1])?)?;

    // When: the bfloat16 profile widens, accumulates in fp32, and stores once.
    let observed = matrix_multiplication(
        &left.view()?,
        &right.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: the independent final-store discriminator and exact dtype are retained.
    assert_eq!(
        observed
            .result()
            .values()
            .first()
            .map(|value| value.to_bits()),
        Some(0xBD05)
    );
    assert_eq!(
        observed.result().element_data_type(),
        ElementDataType::BFloat16
    );
    Ok(())
}

#[test]
fn should_accumulate_in_ascending_order_when_binary32_sum_is_order_sensitive()
-> Result<(), Box<dyn Error>> {
    // Given: finite operands whose reverse-order dot product differs by one binary32 code point.
    let left = Tensor::new(
        f32_values(&[0xBEDC_6873, 0x3D52_6F1F, 0xBDF5_5AE6, 0x3EBB_25A9]),
        TensorShape::new(&[1, 4])?,
    )?;
    let right = Tensor::new(
        f32_values(&[0xBF0F_D694, 0x4125_5AB0, 0x3D55_1283, 0x3F69_1DF6]),
        TensorShape::new(&[4, 1])?,
    )?;

    // When: the matrix kernel traverses the shared axis from zero upward.
    let observed = matrix_multiplication(
        &left.view()?,
        &right.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: it retains ascending-order 0x3F8C_BA70, not reverse-order 0x3F8C_BA71.
    assert_eq!(
        observed
            .result()
            .values()
            .first()
            .map(|value| value.to_bits()),
        Some(0x3F8C_BA70)
    );
    Ok(())
}

#[test]
fn should_reject_when_operand_rank_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: one rank-one operand and one rank-two operand.
    let rank_one = Tensor::new(vec![1.0_f32, 2.0], TensorShape::new(&[2])?)?;
    let two_by_two = Tensor::new(vec![1.0_f32; 4], TensorShape::new(&[2, 2])?)?;

    // When: the invalid-rank pair reaches matrix preflight.
    let observed = matrix_multiplication(
        &rank_one.view()?,
        &two_by_two.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the operation refuses the exact rank mismatch.
    assert!(matches!(observed, Err(OperatorError::RankMismatch)));
    Ok(())
}

#[test]
fn should_reject_when_shared_dimensions_differ() -> Result<(), Box<dyn Error>> {
    // Given: rank-two operands whose contracted dimensions differ.
    let two_by_three = Tensor::new(vec![1.0_f32; 6], TensorShape::new(&[2, 3])?)?;
    let two_by_two = Tensor::new(vec![1.0_f32; 4], TensorShape::new(&[2, 2])?)?;

    // When: the incompatible shapes reach matrix preflight.
    let observed = matrix_multiplication(
        &two_by_three.view()?,
        &two_by_two.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the operation refuses the exact shared-dimension mismatch.
    assert!(matches!(
        observed,
        Err(OperatorError::SharedDimensionMismatch)
    ));
    Ok(())
}

#[test]
fn should_reject_when_storage_differs_from_resolved_profile() -> Result<(), Box<dyn Error>> {
    // Given: finite fp32 operands under the already-resolved bfloat16 profile.
    let finite = Tensor::new(vec![1.0_f32], TensorShape::new(&[1, 1])?)?;

    // When: storage/profile authentication executes before evaluation.
    let observed = matrix_multiplication(
        &finite.view()?,
        &finite.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    );

    // Then: the operation refuses the mismatched closed route.
    assert!(matches!(
        observed,
        Err(OperatorError::UnsupportedViewOrDType)
    ));
    Ok(())
}

#[test]
fn should_reject_atomically_when_operand_is_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: a nonfinite fp32 left operand and a finite right operand.
    let nonfinite = Tensor::new(vec![f32::INFINITY], TensorShape::new(&[1, 1])?)?;
    let finite = Tensor::new(vec![1.0_f32], TensorShape::new(&[1, 1])?)?;

    // When: matrix evaluation reaches the invalid value.
    let observed = matrix_multiplication(
        &nonfinite.view()?,
        &finite.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: no partial result is published.
    assert!(matches!(observed, Err(OperatorError::NonFiniteValue)));
    Ok(())
}

#[test]
fn should_reject_before_allocation_when_result_extent_overflows() {
    // Given: rank-two result dimensions whose checked element count exceeds unsigned 64-bit.
    let output_rows = u64::MAX;
    let output_columns = 2;

    // When: matrix-result storage planning checks the complete extent before allocation.
    let observed = checked_result_storage(output_rows, output_columns);

    // Then: the exact ARCH-001 extent-overflow refusal is returned.
    assert!(matches!(observed, Err(OperatorError::ExtentOverflow)));
}

#[test]
fn should_widen_exactly_when_bfloat16_operand_is_loaded() {
    // Given: one finite negative bfloat16 value with nonzero fraction bits.
    let stored = BFloat16::from_bits(0xC12D);

    // When: the shared monomorphic storage route loads the operand.
    let observed = <BFloat16 as KernelStorage>::load(stored);

    // Then: widening appends exactly sixteen zero fraction bits.
    assert_eq!(observed.map(f32::to_bits), Ok(0xC12D_0000));
}

fn fixture(role: OperandRole, kind: ViewFixtureKind) -> Result<OperandFixture, Box<dyn Error>> {
    let definition = fixture_definition(role, kind);
    let storage_extent = u64::try_from(definition.storage_values.len())?;
    Ok(OperandFixture {
        storage: Tensor::new(
            definition.storage_values,
            TensorShape::new(&[storage_extent])?,
        )?,
        dimensions: definition.dimensions,
        strides: definition.strides,
        offset: definition.offset,
        axis_order: definition.axis_order,
        transform_axes: definition.transform_axes,
        expected_class: definition.expected_class,
    })
}

fn fixture_definition(role: OperandRole, kind: ViewFixtureKind) -> OperandFixtureDefinition {
    match (role, kind) {
        (OperandRole::Left, ViewFixtureKind::Contiguous) => OperandFixtureDefinition {
            storage_values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            dimensions: [2, 3],
            strides: [3, 1],
            offset: 0,
            axis_order: [0, 1],
            transform_axes: [0, 1],
            expected_class: TensorViewClass::ContiguousZeroOffsetRowMajor,
        },
        (OperandRole::Left, ViewFixtureKind::Transposed) => OperandFixtureDefinition {
            storage_values: vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
            dimensions: [2, 3],
            strides: [1, 2],
            offset: 0,
            axis_order: [1, 0],
            transform_axes: [1, 0],
            expected_class: TensorViewClass::TransposedOrPermutedZeroOffset,
        },
        (OperandRole::Left, ViewFixtureKind::Offset) => OperandFixtureDefinition {
            storage_values: vec![99.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            dimensions: [2, 3],
            strides: [3, 1],
            offset: 1,
            axis_order: [0, 1],
            transform_axes: [0, 1],
            expected_class: TensorViewClass::OffsetContiguous,
        },
        (OperandRole::Left, ViewFixtureKind::Strided) => OperandFixtureDefinition {
            storage_values: vec![1.0, 2.0, 3.0, 99.0, 4.0, 5.0, 6.0],
            dimensions: [2, 3],
            strides: [4, 1],
            offset: 0,
            axis_order: [0, 1],
            transform_axes: [0, 1],
            expected_class: TensorViewClass::StridedNoncontiguous,
        },
        (OperandRole::Right, ViewFixtureKind::Contiguous) => OperandFixtureDefinition {
            storage_values: vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            dimensions: [3, 2],
            strides: [2, 1],
            offset: 0,
            axis_order: [0, 1],
            transform_axes: [0, 1],
            expected_class: TensorViewClass::ContiguousZeroOffsetRowMajor,
        },
        (OperandRole::Right, ViewFixtureKind::Transposed) => OperandFixtureDefinition {
            storage_values: vec![7.0, 9.0, 11.0, 8.0, 10.0, 12.0],
            dimensions: [3, 2],
            strides: [1, 3],
            offset: 0,
            axis_order: [1, 0],
            transform_axes: [1, 0],
            expected_class: TensorViewClass::TransposedOrPermutedZeroOffset,
        },
        (OperandRole::Right, ViewFixtureKind::Offset) => OperandFixtureDefinition {
            storage_values: vec![99.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            dimensions: [3, 2],
            strides: [2, 1],
            offset: 1,
            axis_order: [0, 1],
            transform_axes: [0, 1],
            expected_class: TensorViewClass::OffsetContiguous,
        },
        (OperandRole::Right, ViewFixtureKind::Strided) => OperandFixtureDefinition {
            storage_values: vec![7.0, 8.0, 99.0, 9.0, 10.0, 99.0, 11.0, 12.0],
            dimensions: [3, 2],
            strides: [3, 1],
            offset: 0,
            axis_order: [0, 1],
            transform_axes: [0, 1],
            expected_class: TensorViewClass::StridedNoncontiguous,
        },
    }
}

fn bits(values: &[u16]) -> Vec<BFloat16> {
    values.iter().copied().map(BFloat16::from_bits).collect()
}

fn f32_values(values: &[u32]) -> Vec<f32> {
    values.iter().copied().map(f32::from_bits).collect()
}
