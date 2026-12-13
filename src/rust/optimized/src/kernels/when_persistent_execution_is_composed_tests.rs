//! Same-arithmetic scheduling, tail and capacity controls, not an instruction-level qualification.

use super::*;
use crate::runner::persistent_execution;

#[test]
fn should_preserve_every_bit_when_persistent_workers_replace_scoped_workers()
-> Result<(), KernelError> {
    // Given: borrowed, offset and transposed views span row, lane and contraction tails.
    let left_storage: Vec<_> = (0..180).map(|index| (index as f32 - 83.0) / 31.0).collect();
    let right_storage: Vec<_> = (0..130).map(|index| (index as f32 - 55.0) / 29.0).collect();
    let left = MatrixView::new(
        &left_storage,
        MatrixLayout {
            rows: 19,
            columns: 9,
            row_stride: 9,
            column_stride: 1,
            offset: 1,
        },
    )?;
    let right = MatrixView::new(
        &right_storage,
        MatrixLayout {
            rows: 13,
            columns: 9,
            row_stride: 9,
            column_stride: 1,
            offset: 1,
        },
    )?;
    let bias = [0.125; 13];
    let baseline = MatrixProductExecution {
        workers: 2,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: None,
        completed_products: None,
    };
    let persistent = persistent_execution(2, 1)?;
    let evaluate = |execution| matrix_product::<4>(left, right.transpose(), Some(&bias), execution);
    let expected = evaluate(baseline)?;
    // When: repeated calls borrow the same inputs on the same explicitly owned pool.
    for _ in 0..3 {
        let actual = evaluate(persistent.clone())?;
        // Then: scheduling changes no contraction, address or bias/store boundary.
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
fn should_refuse_capacity_mismatch_when_execution_and_pool_disagree() -> Result<(), KernelError> {
    // Given: a real two-worker pool and a caller incorrectly declaring three workers.
    let mut execution = persistent_execution(2, 1)?;
    execution.workers = 3;
    let values = [1.0];
    let view = MatrixView::new(
        &values,
        MatrixLayout {
            rows: 1,
            columns: 1,
            row_stride: 1,
            column_stride: 1,
            offset: 0,
        },
    )?;
    // When: the existing kernel owns one fresh result candidate.
    let result = matrix_product::<4>(view, view, None, execution);
    // Then: it refuses rather than silently scheduling a substituted capacity.
    assert_eq!(result, Err(KernelError::InvalidExecution));
    Ok(())
}

#[test]
fn should_refuse_zero_work_threshold_when_persistent_execution_is_composed() {
    // Given: invalid scheduling geometry must not start a default pool.
    // When: the runner composes the explicit executor.
    let result = persistent_execution(2, 0);
    // Then: the typed refusal preserves the existing threshold requirement.
    assert_eq!(result.err(), Some(KernelError::InvalidExecution));
}
