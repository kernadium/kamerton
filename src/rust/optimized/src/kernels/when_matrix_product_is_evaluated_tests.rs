//! Independent integral controls and exact within-route partition repeatability.

use super::{KernelError, MatrixProductExecution, MatrixView, matrix_product};
use rstest::rstest;

#[test]
fn should_keep_target_rounding_and_preserve_inactive_scalar_tail_lanes() {
    use super::OutputLaneArithmetic;
    // Given: (1+2^-23)*(1-2^-23)-1 is -2^-46 fused and +0 with separate rounding.
    // When: the scalar tile evaluates one active lane, beside an inactive NaN.
    let observed = super::output_tile::ScalarLanes.accumulate_product(
        1.0 + f32::EPSILON,
        [1.0 - f32::EPSILON, f32::NAN],
        [-1.0, -1.0],
        1,
    );
    // Then: target rounding applies only to the active lane; the sentinel remains unchanged.
    let expected = if cfg!(target_arch = "wasm32") {
        0.0_f32
    } else {
        -f32::EPSILON.powi(2)
    };
    assert_eq!(
        observed.map(f32::to_bits),
        [expected.to_bits(), (-1.0_f32).to_bits()]
    );
}

#[rstest]
#[case::one(1)]
#[case::three(3)]
#[case::fifteen(15)]
#[case::full(16)]
fn should_leave_inactive_scalar_accumulators_untouched_when_output_width_is_narrow(
    #[case] active: usize,
) {
    // Given: finite active operands and NaN sentinels in nonlogical padded lanes.
    use super::OutputLaneArithmetic;
    let mut strip = [f32::NAN; 16];
    strip[..active].fill(3.0);
    // When: the actual scalar arithmetic executes the declared active output width.
    let result = super::output_tile::ScalarLanes.accumulate_product(2.0, strip, [1.0; 16], active);
    // Then: only active lanes accumulate products; inactive NaNs never enter arithmetic.
    assert_eq!(&result[..active], vec![7.0; active]);
    assert_eq!(&result[active..], vec![1.0; 16 - active]);
}

#[test]
fn should_borrow_only_the_existing_logical_row_when_a_contiguous_strip_is_requested()
-> Result<(), KernelError> {
    // Given: admitted logical FP32 elements with NaN-poisoned physical row padding.
    let values = [f32::NAN, 1.0, 2.0, 3.0, f32::NAN, 4.0, 5.0, 6.0];
    let view = MatrixView::new(
        &values,
        super::MatrixLayout {
            rows: 2,
            columns: 3,
            row_stride: 4,
            column_stride: 1,
            offset: 1,
        },
    )?;
    // When: the production port borrows a tail and rejects a logical-domain overrun.
    let strip = view.binary32_strip(1, 1, 2);
    let overrun = view.binary32_strip(1, 1, 3);
    // Then: the strip aliases existing finite storage, without gathering padding or copying.
    assert_eq!(strip, Some(&values[6..8]));
    assert!(std::ptr::eq(
        strip.ok_or(KernelError::StorageExtent)?.as_ptr(),
        values[6..].as_ptr()
    ));
    assert_eq!(overrun, None);
    assert_eq!(view.transpose().binary32_strip(0, 0, 1), None);
    Ok(())
}

fn execution(workers: usize) -> MatrixProductExecution {
    MatrixProductExecution {
        workers,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: None,
        completed_products: None,
    }
}

#[test]
fn should_preserve_independent_integral_products_when_tiles_and_tails_are_used()
-> Result<(), KernelError> {
    // Given: nine output rows, five columns and three contraction terms span both tile tails.
    // derived: 8+1 rows and 4+1 columns exercise the inherited row tile and a four-lane test geometry.
    let left_values = [1.0, 2.0, 3.0].repeat(9);
    let right_values = [1.0, 2.0, 3.0, 4.0, 5.0].repeat(3);
    let left = MatrixView::new(
        &left_values,
        crate::kernels::MatrixLayout {
            rows: 9,
            columns: 3,
            row_stride: 3,
            column_stride: 1,
            offset: 0,
        },
    )?;
    let right = MatrixView::new(
        &right_values,
        crate::kernels::MatrixLayout {
            rows: 3,
            columns: 5,
            row_stride: 5,
            column_stride: 1,
            offset: 0,
        },
    )?;
    // When: the full microkernel and its scalar edge produce the same logical contraction.
    let result = matrix_product::<4>(left, right, None, execution(2))?;
    let mut destination = vec![f32::NAN; 45];
    let backing = destination.as_ptr();
    super::matrix_product_into::<4>(left, right, None, execution(2), &mut destination)?;
    // Then: exact integer algebra independently gives (1+2+3)*[1,2,3,4,5] for each row.
    assert_eq!(result, [6.0, 12.0, 18.0, 24.0, 30.0].repeat(9));
    assert_eq!(destination, result);
    assert_eq!(destination.as_ptr(), backing);
    let mut malformed = [123.0];
    assert_eq!(
        super::matrix_product_into::<4>(left, right, None, execution(2), &mut malformed),
        Err(KernelError::InvalidShape)
    );
    assert_eq!(malformed, [123.0]);
    assert_eq!(left_values, [1.0, 2.0, 3.0].repeat(9));
    assert_eq!(right_values, [1.0, 2.0, 3.0, 4.0, 5.0].repeat(3));
    Ok(())
}

#[test]
fn should_preserve_bits_when_only_output_worker_ownership_changes() -> Result<(), KernelError> {
    // Given: nonintegral finite values and output extents crossing multiple row partitions.
    let left_values: Vec<f32> = (0..171).map(|index| (index as f32 - 83.0) / 31.0).collect();
    let right_values: Vec<f32> = (0..117).map(|index| (index as f32 - 55.0) / 29.0).collect();
    let left = MatrixView::new(
        &left_values,
        crate::kernels::MatrixLayout {
            rows: 19,
            columns: 9,
            row_stride: 9,
            column_stride: 1,
            offset: 0,
        },
    )?;
    let right = MatrixView::new(
        &right_values,
        crate::kernels::MatrixLayout {
            rows: 9,
            columns: 13,
            row_stride: 13,
            column_stride: 1,
            offset: 0,
        },
    )?;
    // When: one worker and four workers run the identical tiled contraction.
    let serial = matrix_product::<4>(left, right, None, execution(1))?;
    let parallel = matrix_product::<4>(left, right, None, execution(4))?;
    let repeated = matrix_product::<4>(left, right, None, execution(4))?;
    // Then: scheduling never changes a reduction, and same-route repetition retains every bit.
    let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert_eq!(bits(serial), bits(parallel.clone()));
    assert_eq!(bits(parallel), bits(repeated));
    Ok(())
}

#[test]
fn should_read_offset_transpose_views_when_unused_padding_is_nonfinite() -> Result<(), KernelError>
{
    // Given: a two-by-two matrix starts inside padded storage and the other input is transposed.
    let storage = [f32::NAN, 1.0, 2.0, f32::NAN, 3.0, 4.0, f32::NAN];
    let values = [5.0, 6.0, 7.0, 8.0];
    let left = MatrixView::new(
        &storage,
        crate::kernels::MatrixLayout {
            rows: 2,
            columns: 2,
            row_stride: 3,
            column_stride: 1,
            offset: 1,
        },
    )?;
    let right = MatrixView::new(
        &values,
        crate::kernels::MatrixLayout {
            rows: 2,
            columns: 2,
            row_stride: 2,
            column_stride: 1,
            offset: 0,
        },
    )?
    .transpose();
    // When: addressing uses only logical values, without reading or materializing padding.
    let result = matrix_product::<4>(left, right, None, execution(2))?;
    // Then: independent products reflect the declared views, not their physical buffer order.
    assert_eq!(result, [17.0, 23.0, 39.0, 53.0]);
    assert!(storage[0].is_nan());
    Ok(())
}

#[test]
fn should_fuse_head_bias_when_wide_dot_is_not_yet_an_activation_store() -> Result<(), KernelError> {
    // Given: an exact wide dot of 257 and head bias -256, which must precede BF16 rounding.
    // derived: BF16 RNE(257)=256, so storing the pre-bias dot would incorrectly yield zero.
    let left_values = [257.0];
    let right_values = [1.0];
    let left = MatrixView::new(
        &left_values,
        crate::kernels::MatrixLayout {
            rows: 1,
            columns: 1,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    )?;
    let right = MatrixView::new(
        &right_values,
        crate::kernels::MatrixLayout {
            rows: 1,
            columns: 1,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    )?;
    // When: the head consumes the dot and bias as one compound operator.
    let result = matrix_product::<4>(left, right, Some(&[-256.0]), execution(1))?;
    // Then: the one logical result is one, never the zero from a stored pre-bias dot.
    assert_eq!(result, [1.0]);
    Ok(())
}

#[test]
fn should_refuse_nonfinite_output_when_finite_operands_overflow() -> Result<(), KernelError> {
    // Given: a finite pair whose binary32 product cannot be represented.
    let left_values = [f32::MAX];
    let right_values = [2.0];
    let left = MatrixView::new(
        &left_values,
        crate::kernels::MatrixLayout {
            rows: 1,
            columns: 1,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    )?;
    let right = MatrixView::new(
        &right_values,
        crate::kernels::MatrixLayout {
            rows: 1,
            columns: 1,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    )?;
    // When: the owned candidate reaches an overflowing product.
    let result = matrix_product::<4>(left, right, None, execution(1));
    // Then: no partial output is returned and borrowed inputs remain unchanged.
    assert_eq!(result, Err(KernelError::NonFinite));
    assert_eq!(left_values, [f32::MAX]);
    assert_eq!(right_values, [2.0]);
    Ok(())
}

#[test]
fn should_refuse_zero_geometry_when_a_microkernel_has_no_lanes() -> Result<(), KernelError> {
    // Given: one valid multiplication and an invalid compile-target lane extent.
    let values = [1.0];
    let view = MatrixView::new(
        &values,
        crate::kernels::MatrixLayout {
            rows: 1,
            columns: 1,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    )?;
    // When: the caller supplies no lanes.
    let result = matrix_product::<0>(view, view, None, execution(1));
    // Then: the invalid execution is rejected before any divide or worker launch.
    assert_eq!(result, Err(KernelError::InvalidExecution));
    Ok(())
}

#[test]
fn should_refuse_nonfinite_input_when_a_logical_operand_is_invalid() -> Result<(), KernelError> {
    // Given: a NaN at a logically addressed operand, not outside the view in padding.
    let left_values = [f32::NAN];
    // When: the operand boundary is admitted before output allocation or numerical work.
    let result = MatrixView::new(
        &left_values,
        crate::kernels::MatrixLayout {
            rows: 1,
            columns: 1,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    );
    // Then: no result is published and the source NaN retains its original payload bits.
    assert!(matches!(result, Err(KernelError::NonFinite)));
    assert_eq!(left_values[0].to_bits(), f32::NAN.to_bits());
    Ok(())
}

#[test]
fn should_refuse_wrong_bias_extent_when_the_head_contract_does_not_join() -> Result<(), KernelError>
{
    // Given: a one-column head with a two-element bias.
    let values = [1.0];
    let view = MatrixView::new(
        &values,
        crate::kernels::MatrixLayout {
            rows: 1,
            columns: 1,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    )?;
    // When: shape validation attempts to join the optional head bias.
    let result = matrix_product::<4>(view, view, Some(&[2.0, 3.0]), execution(1));
    // Then: malformed input is refused before any head result is returned.
    assert_eq!(result, Err(KernelError::InvalidShape));
    Ok(())
}

#[rstest::rstest]
#[case::empty(0, 1, KernelError::InvalidShape)]
#[case::outside_storage(2, 1, KernelError::StorageExtent)]
fn should_refuse_invalid_view_geometry_before_reading_storage(
    #[case] rows: usize,
    #[case] columns: usize,
    #[case] expected: KernelError,
) {
    // Given: the explicit empty or out-of-borrow shape from this case.
    // When: the public view boundary admits that shape against the one-element borrow.
    let observed = MatrixView::new(
        &[1.0],
        crate::kernels::MatrixLayout {
            rows,
            columns,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    );
    // Then: the specific address/shape error fires before arithmetic.
    assert!(matches!(observed, Err(error) if error == expected));
}

#[test]
fn should_refuse_allocation_when_a_valid_broadcast_view_exceeds_vec_capacity()
-> Result<(), KernelError> {
    // Given: zero row stride legally addresses one finite scalar at each output row.
    // Derived: this many f32 elements exceeds isize::MAX bytes without address overflow.
    let rows = (isize::MAX as usize / size_of::<f32>() + 1).next_multiple_of(8);
    let left = MatrixView::new(
        &[1.0],
        crate::kernels::MatrixLayout {
            rows,
            columns: 1,
            row_stride: 0,
            column_stride: 1,
            offset: 0,
        },
    )?;
    let right = MatrixView::new(
        &[1.0],
        crate::kernels::MatrixLayout {
            rows: 1,
            columns: 1,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    )?;
    // When: the production matrix product attempts its result allocation.
    // Then: Vec's capacity guard fires; no giant buffer is allocated.
    assert_eq!(
        matrix_product::<4>(left, right, None, execution(1)),
        Err(KernelError::Allocation)
    );
    Ok(())
}
