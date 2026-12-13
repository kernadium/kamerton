//! Fallible panel-scratch reservation controls and witness preservation on allocation refusal.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use kamerton_dtypes::BFloat16;
use rstest::rstest;

use super::when_portable_lanes_are_selected_tests::{
    dense_view, portable_exec, raw_bits, synthetic_packed_inputs,
};
use super::*;
use crate::kernels::{
    MatrixProductExecution, PackedBFloat16Panel, SCALAR_OUTPUT_LANES, ScalarOutputLanes,
    matrix_product, matrix_product_packed,
};

#[test]
fn should_refuse_allocation_when_panel_scratch_exceeds_vec_capacity() {
    // Given: an element count whose byte size exceeds isize::MAX without exhausting host memory.
    let impossible_len = isize::MAX as usize / size_of::<f32>() + 1;
    // When: panel scratch attempts fallible reservation for the A or B packing buffer.
    let first_refusal = blocked_gemm::try_prepare_scratch_pair(impossible_len, 0);
    let second_refusal = blocked_gemm::try_prepare_scratch_pair(16, impossible_len);
    let valid = blocked_gemm::try_prepare_scratch_pair(16, 32);
    // Then: impossible reservations return KernelError::Allocation and valid sizes succeed.
    assert_eq!(first_refusal, Err(KernelError::Allocation));
    assert_eq!(second_refusal, Err(KernelError::Allocation));
    assert_eq!(valid, Ok(()));
}

#[rstest]
#[case::blocked_a_pack_growth(false, 9, 0)]
#[case::blocked_b_pack_growth(false, 9, 1)]
#[case::single_row_packed_growth(true, 1, 0)]
#[case::multi_row_packed_b_growth(true, 9, 1)]
fn should_refuse_allocation_without_advancing_witness_when_scratch_growth_fails(
    #[case] packed_route: bool,
    #[case] rows: usize,
    #[case] fail_after_growths: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: finite BF16 operands, a packed panel, a completion witness, and an injected refusal.
    let (terms, columns) = (37, 33);
    let (left_bf16, weights_bf16, bias) = synthetic_packed_inputs(rows, terms, columns);
    let left_view = dense_view(&left_bf16, rows, terms)?;
    let weight_view = dense_view(&weights_bf16, columns, terms)?;
    let right_view = weight_view.transpose();
    let lanes = Arc::new(PortableOutputLanes::new());
    let width = lanes.packed_panel_width().ok_or("missing packed width")?;
    let witness = Arc::new(AtomicU64::new(0));
    let mut execution = portable_exec(&lanes, 1)?;
    execution.completed_products = Some(witness.clone());
    let packed = PackedBFloat16Panel::pack_transposed(weight_view, width, &execution)?;
    let scalar_exec = MatrixProductExecution {
        workers: 1,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: Some(Arc::new(ScalarOutputLanes)),
        completed_products: None,
    };
    let expected =
        matrix_product::<SCALAR_OUTPUT_LANES>(left_view, right_view, Some(&bias), scalar_exec)?;
    // When: the first evaluation hits the injected scratch refusal and a retry runs normally.
    let run_once = || {
        if packed_route {
            matrix_product_packed::<SCALAR_OUTPUT_LANES>(
                left_view,
                right_view,
                Some(&packed),
                Some(&bias),
                execution.clone(),
            )
        } else {
            matrix_product::<SCALAR_OUTPUT_LANES>(
                left_view,
                right_view,
                Some(&bias),
                execution.clone(),
            )
        }
    };
    let (refused, witness_after_refusal, recovered, witness_after_recovery) =
        blocked_gemm::with_injected_scratch_failure(fail_after_growths, || {
            let refused = run_once();
            let after_refusal = witness.load(Ordering::Relaxed);
            let recovered = run_once();
            let after_recovery = witness.load(Ordering::Relaxed);
            (refused, after_refusal, recovered, after_recovery)
        });
    // Then: refusal returns Allocation without advancing the witness, and retry recovers exact bits.
    assert_eq!(refused, Err(KernelError::Allocation));
    assert_eq!(witness_after_refusal, 0);
    assert_eq!(raw_bits(&recovered?), raw_bits(&expected));
    assert_eq!(witness_after_recovery, 1);
    Ok(())
}

#[derive(Debug)]
struct RefuseFirstTileLanes {
    inner: PortableOutputLanes,
    evaluated_siblings: AtomicUsize,
}

impl OutputLaneEvaluator for RefuseFirstTileLanes {
    fn mechanism(&self) -> OutputLaneMechanism {
        self.inner.mechanism()
    }

    fn lanes(&self) -> usize {
        self.inner.lanes()
    }

    fn packed_panel_width(&self) -> Option<usize> {
        self.inner.packed_panel_width()
    }

    fn evaluate(
        &self,
        left: MatrixOperand<'_>,
        right: MatrixOperand<'_>,
        bias: Option<&[f32]>,
        first_row: usize,
        output: &mut OutputTileBuffer<'_, f32>,
    ) -> Result<(), KernelError> {
        if first_row == 0 {
            return Err(KernelError::Allocation);
        }
        self.evaluated_siblings.fetch_add(1, Ordering::Relaxed);
        self.inner.evaluate(left, right, bias, first_row, output)
    }

    fn evaluate_packed(
        &self,
        left: MatrixOperand<'_>,
        right_packed: PackedBFloat16Slice<'_>,
        right_fallback: MatrixView<'_, BFloat16>,
        bias: Option<&[f32]>,
        first_row: usize,
        output: &mut OutputTileBuffer<'_, f32>,
    ) -> Result<(), KernelError> {
        if first_row == 0 {
            return Err(KernelError::Allocation);
        }
        self.evaluated_siblings.fetch_add(1, Ordering::Relaxed);
        self.inner
            .evaluate_packed(left, right_packed, right_fallback, bias, first_row, output)
    }
}

#[test]
fn should_refuse_allocation_without_advancing_witness_when_one_pooled_worker_tile_fails()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a 4-worker pool where tile zero refuses allocation while sibling tiles evaluate.
    let (rows, terms, columns) = (32, 19, 33);
    let (left_bf16, weights_bf16, bias) = synthetic_packed_inputs(rows, terms, columns);
    let left_view = dense_view(&left_bf16, rows, terms)?;
    let weight_view = dense_view(&weights_bf16, columns, terms)?;
    let right_view = weight_view.transpose();
    let refusing = Arc::new(RefuseFirstTileLanes {
        inner: PortableOutputLanes::new(),
        evaluated_siblings: AtomicUsize::new(0),
    });
    let width = refusing
        .packed_panel_width()
        .ok_or("missing packed width")?;
    let witness = Arc::new(AtomicU64::new(0));
    let execution = MatrixProductExecution {
        workers: 4,
        minimum_work_per_worker: 1,
        executor: Some(Arc::new(crate::backend_adapter::PersistentWorkerPool::new(
            4,
        )?)),
        output_lanes: Some(refusing.clone()),
        completed_products: Some(witness.clone()),
    };
    let packed = PackedBFloat16Panel::pack_transposed(weight_view, width, &execution)?;
    // When: unpacked and packed products run across all four pooled workers.
    let blocked_outcome = matrix_product::<SCALAR_OUTPUT_LANES>(
        left_view,
        right_view,
        Some(&bias),
        execution.clone(),
    );
    let packed_outcome = matrix_product_packed::<SCALAR_OUTPUT_LANES>(
        left_view,
        right_view,
        Some(&packed),
        Some(&bias),
        execution,
    );
    // Then: sibling worker tiles executed, both calls refused allocation, and witness stayed zero.
    assert_eq!(blocked_outcome, Err(KernelError::Allocation));
    assert_eq!(packed_outcome, Err(KernelError::Allocation));
    assert_eq!(witness.load(Ordering::Relaxed), 0);
    assert!(refusing.evaluated_siblings.load(Ordering::Relaxed) >= 6);
    Ok(())
}
