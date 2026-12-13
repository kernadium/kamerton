//! Focused host-boundary and CPU-runtime tests for CubeCL matrix multiplication.

#[path = "when_matrix_multiplication_is_exercised_tests/reference_tests.rs"]
mod reference_tests;
use reference_tests as reference;

use std::error::Error;

use super::*;
use reference::{MatrixReferenceCase, assert_reference, scalar_reference};

#[test]
fn should_borrow_operands_when_matrix_request_is_constructed() -> Result<(), Box<dyn Error>> {
    // Given: exact compatible shapes and row-major operand buffers.
    let left_shape = TensorShape::new(&[2, 3])?;
    let right_shape = TensorShape::new(&[3, 1])?;
    let left = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let right = [0.5_f32, -1.0, 2.0];

    // When: the host-only matrix request validates its complete boundary.
    let request = MatrixMultiplicationHostRequest::new(&left_shape, &left, &right_shape, &right)?;

    // Then: both inputs remain borrowed and the checked result shape is independently owned.
    assert!(core::ptr::eq(request.left_shape(), &left_shape));
    assert!(core::ptr::eq(request.right_shape(), &right_shape));
    assert!(core::ptr::eq(request.left(), left.as_slice()));
    assert!(core::ptr::eq(request.right(), right.as_slice()));
    assert_eq!(request.result_shape().dimensions(), [2, 1].as_slice());
    assert!(!core::ptr::eq(request.result_shape(), &left_shape));
    assert!(!core::ptr::eq(request.result_shape(), &right_shape));
    Ok(())
}

#[test]
fn should_refuse_operand_when_matrix_rank_is_not_two() -> Result<(), Box<dyn Error>> {
    // Given: distinct rank-one shapes in each operand position.
    let rank_one = TensorShape::new(&[1])?;
    let rank_two = TensorShape::new(&[1, 1])?;

    // When: each invalid operand reaches the rank-two host boundary.
    let left = MatrixMultiplicationHostRequest::new(&rank_one, &[1.0], &rank_two, &[1.0]);
    let right = MatrixMultiplicationHostRequest::new(&rank_two, &[1.0], &rank_one, &[1.0]);

    // Then: the exact operand role and rank are reported before upload.
    assert_eq!(
        left,
        Err(CubeClGraphError::InvalidRank {
            role: CubeClGraphTensorRole::MatrixLeft,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        right,
        Err(CubeClGraphError::InvalidRank {
            role: CubeClGraphTensorRole::MatrixRight,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_shapes_when_matrix_shared_dimensions_differ() -> Result<(), Box<dyn Error>> {
    // Given: `[2,3]` and `[2,1]` shapes with different contracted dimensions.
    let left_shape = TensorShape::new(&[2, 3])?;
    let right_shape = TensorShape::new(&[2, 1])?;

    // When: matrix request construction compares the complete rank-two shapes.
    let observed = MatrixMultiplicationHostRequest::new(&left_shape, &[], &right_shape, &[]);

    // Then: mismatch is refused before irrelevant host-buffer extents are inspected.
    assert_eq!(
        observed,
        Err(CubeClGraphError::SharedDimensionMismatch { left: 3, right: 2 })
    );
    Ok(())
}

#[test]
fn should_refuse_right_operand_when_matrix_extent_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: compatible shapes and a short right buffer.
    let left_shape = TensorShape::new(&[1, 2])?;
    let right_shape = TensorShape::new(&[2, 2])?;

    // When: matrix request construction validates exact logical extents.
    let observed = MatrixMultiplicationHostRequest::new(
        &left_shape,
        &[1.0, 2.0],
        &right_shape,
        &[1.0, 2.0, 3.0],
    );

    // Then: the exact right-operand count is refused before upload.
    assert_eq!(
        observed,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::MatrixRight,
            expected: 4,
            actual: 3,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_operand_when_matrix_host_value_is_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: a finite left scalar and a nonfinite right scalar.
    let shape = TensorShape::new(&[1, 1])?;

    // When: the request validates both host operands in deterministic role order.
    let observed = MatrixMultiplicationHostRequest::new(&shape, &[1.0], &shape, &[f32::INFINITY]);

    // Then: the exact input role and index are quarantined before CubeCL executes.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::MatrixRight,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_result_shape_when_matrix_element_count_overflows() {
    // Given: positive result dimensions whose product exceeds the shared u64 count domain.

    // When: result-shape construction checks the complete extent.
    let observed = checked_result_shape(u64::MAX, 2);

    // Then: the exact dimensions are refused before any allocation is attempted.
    assert_eq!(
        observed,
        Err(CubeClGraphError::MatrixResultShapeOutOfRange {
            output_rows: u64::MAX,
            output_columns: 2,
        })
    );
}

#[test]
fn should_match_scalar_reference_when_rectangular_matrices_execute() -> Result<(), Box<dyn Error>> {
    // Given: multiple rectangular fixtures with signed and zero fp32 values.
    let cases = [
        MatrixReferenceCase {
            case_id: "two_by_three_by_two",
            left_dimensions: [2, 3],
            right_dimensions: [3, 2],
            left: &[1.0, 2.0, 3.0, -1.0, 0.5, 4.0],
            right: &[2.0, -1.0, 0.0, 3.0, -2.0, 0.5],
        },
        MatrixReferenceCase {
            case_id: "three_by_one_by_four",
            left_dimensions: [3, 1],
            right_dimensions: [1, 4],
            left: &[2.0, -3.0, 0.75],
            right: &[0.25, -2.0, 4.0, 1.5],
        },
    ];

    // When: CubeCL and an independent ascending scalar reference evaluate each case twice.
    for case in cases {
        let left_shape = TensorShape::new(&case.left_dimensions)?;
        let right_shape = TensorShape::new(&case.right_dimensions)?;
        let request =
            MatrixMultiplicationHostRequest::new(&left_shape, case.left, &right_shape, case.right)?;
        let observed = execute_matrix_multiplication_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            request.clone(),
        )?;
        let repeated = execute_matrix_multiplication_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            request,
        )?;
        let expected = scalar_reference(case);

        // Then: exact scalar bits, repeatability, shape, and fresh ownership agree.
        assert_eq!(observed, repeated, "{}:repeat", case.case_id);
        assert_reference(case, &left_shape, &right_shape, &observed, &expected);
    }
    Ok(())
}

#[test]
fn should_accumulate_ascending_when_matrix_sum_is_order_sensitive() -> Result<(), Box<dyn Error>> {
    // Given: one dot product whose reverse traversal differs by one binary32 code point.
    let left_shape = TensorShape::new(&[1, 4])?;
    let right_shape = TensorShape::new(&[4, 1])?;
    let left = values_from_bits(&[0xBEDC_6873, 0x3D52_6F1F, 0xBDF5_5AE6, 0x3EBB_25A9]);
    let right = values_from_bits(&[0xBF0F_D694, 0x4125_5AB0, 0x3D55_1283, 0x3F69_1DF6]);
    let request = MatrixMultiplicationHostRequest::new(&left_shape, &left, &right_shape, &right)?;

    // When: one CubeCL work unit traverses the shared axis from zero upward.
    let observed = execute_matrix_multiplication_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    )?;

    // Then: CPU execution retains ascending 0x3f8cba70, not reverse 0x3f8cba71.
    assert_eq!(observed.values()[0].to_bits(), 0x3F8C_BA70);
    Ok(())
}

#[test]
fn should_allow_clean_followup_when_matrix_result_is_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: finite scalar operands whose product overflows binary32 output storage.
    let shape = TensorShape::new(&[1, 1])?;
    let bad_request = MatrixMultiplicationHostRequest::new(&shape, &[f32::MAX], &shape, &[2.0])?;
    let bad = execute_matrix_multiplication_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        bad_request,
    );

    // When: an independent clean request follows the rejected output.
    let clean_request = MatrixMultiplicationHostRequest::new(&shape, &[2.0], &shape, &[3.0])?;
    let clean = execute_matrix_multiplication_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        clean_request,
    )?;

    // Then: the bad result is quarantined and no state contaminates the clean result.
    assert_eq!(
        bad,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::MatrixMultiplicationResult,
            index: 0,
        })
    );
    assert_eq!(clean.values(), [6.0].as_slice());
    Ok(())
}

fn values_from_bits(bits: &[u32]) -> Vec<f32> {
    bits.iter().copied().map(f32::from_bits).collect()
}
