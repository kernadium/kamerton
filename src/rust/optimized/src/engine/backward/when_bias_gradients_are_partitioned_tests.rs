//! Exact fixed-order bias reduction across worker counts, and joined-executor failure controls.

use super::bias_gradient;
use crate::engine::{ComputeProfile, EngineError, LogicalTensor};
use crate::kernels::{KernelError, MatrixProductExecution};
use rstest::rstest;
use std::error::Error;

fn execution(workers: usize, pooled: bool) -> Result<MatrixProductExecution, KernelError> {
    if pooled {
        crate::runner::persistent_execution(workers, 1)
    } else {
        Ok(MatrixProductExecution {
            workers,
            minimum_work_per_worker: 1,
            executor: None,
            output_lanes: None,
            completed_products: None,
        })
    }
}

#[rstest]
#[case::bf16_scoped_one(ComputeProfile::BFloat16, 1, false)]
#[case::bf16_scoped_two(ComputeProfile::BFloat16, 2, false)]
#[case::bf16_scoped_three(ComputeProfile::BFloat16, 3, false)]
#[case::bf16_scoped_excess(ComputeProfile::BFloat16, 12, false)]
#[case::bf16_pool_two(ComputeProfile::BFloat16, 2, true)]
#[case::bf16_pool_three(ComputeProfile::BFloat16, 3, true)]
#[case::fp32_scoped_one(ComputeProfile::Binary32, 1, false)]
#[case::fp32_scoped_two(ComputeProfile::Binary32, 2, false)]
#[case::fp32_scoped_three(ComputeProfile::Binary32, 3, false)]
#[case::fp32_scoped_excess(ComputeProfile::Binary32, 12, false)]
#[case::fp32_pool_two(ComputeProfile::Binary32, 2, true)]
#[case::fp32_pool_three(ComputeProfile::Binary32, 3, true)]
fn should_retain_ascending_row_bits_when_bias_columns_have_distinct_owners(
    #[case] profile: ComputeProfile,
    #[case] workers: usize,
    #[case] pooled: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: exact stored values distinguish an ascending sum (3) from regrouping (4).
    // In ascending order 2^24 + 1 rounds back to 2^24, so the first 1 is lost and the fold ends at 3.
    let rows = [16_777_216.0_f32, 1.0, -16_777_216.0, 1.0, 2.0];
    let gradient = LogicalTensor::store(
        rows.into_iter().flat_map(|value| [value; 9]).collect(),
        rows.len(),
        9,
        profile,
    )?;
    let before = gradient.record("gradient")?;
    // When: one worker, or scoped or pooled workers, own the nine complete columns.
    let actual = bias_gradient(&gradient, &execution(workers, pooled)?)?;
    // Then: every column keeps the serial fold's bits and the borrowed input is untouched.
    assert_eq!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [3.0_f32.to_bits(); 9]
    );
    assert_eq!(gradient.record("gradient")?, before);
    Ok(())
}

#[rstest]
#[case::bf16(ComputeProfile::BFloat16)]
#[case::fp32(ComputeProfile::Binary32)]
fn should_refuse_nonfinite_bias_sums_when_finite_rows_overflow(
    #[case] profile: ComputeProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: 2^127 is finite and exactly representable in both admitted compute stores.
    let gradient = LogicalTensor::store(vec![f32::from_bits(0x7f00_0000); 27], 3, 9, profile)?;
    let before = gradient.record("gradient")?;
    // When: the fixed ascending sums overflow in independent column partitions.
    let refused = bias_gradient(&gradient, &execution(3, true)?);
    // Then: the existing nonfinite refusal is retained and no source is mutated.
    assert!(matches!(refused, Err(EngineError::NonFinite)));
    assert_eq!(gradient.record("gradient")?, before);
    Ok(())
}

#[test]
fn should_refuse_joined_worker_failure_when_a_bias_column_job_unwinds() -> Result<(), Box<dyn Error>>
{
    use crate::engine::when_persistent_workers_execute_graphs_tests::PlantedFailure;
    use std::sync::{Arc, atomic::AtomicBool};
    // Given: the existing failure seam wraps an actual owned pool and a finite gradient.
    let gradient = LogicalTensor::store(vec![1.0; 27], 3, 9, ComputeProfile::Binary32)?;
    let before = gradient.record("gradient")?;
    let mut execution = execution(3, true)?;
    execution.executor = Some(Arc::new(PlantedFailure {
        actual: execution.executor.take().ok_or("owned pool absent")?,
        fail_next: Arc::new(AtomicBool::new(true)),
    }));
    // When: a real column job completes and then unwinds before the sums are returned.
    let refused = bias_gradient(&gradient, &execution);
    // Then: the joined-worker refusal discards the candidate and leaves the input intact.
    assert!(matches!(
        refused,
        Err(EngineError::Kernel(KernelError::WorkerFailure))
    ));
    assert_eq!(gradient.record("gradient")?, before);
    Ok(())
}
