//! Real device summaries retain logical ordering, not numeric status priority.

use super::*;
use crate::backend_adapter::optimizer::step_launch::upload_unsigned64;

#[test]
fn should_preserve_first_status_across_summary_tails_on_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: CPU device client for status summary.
    // When: evaluating ordered summary tails across CPU launch.
    // Then: logical status ordering is preserved.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    require_ordered_summaries(&client)
}

#[cfg(feature = "hip")]
#[test]
fn should_preserve_first_status_across_summary_tails_on_hip()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: HIP device client for status summary.
    // When: evaluating ordered summary tails across HIP launch.
    // Then: logical status ordering is preserved.
    let client = cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client();
    require_ordered_summaries(&client)
}

fn require_ordered_summaries(client: &Client) -> Result<(), Box<dyn std::error::Error>> {
    // Given: exact and partial summary groups, including more than two levels.
    for count in [1, 255, 256, 257, 65_537] {
        let mut values = vec![STATUS_OK; count];
        // When: all statuses are successful, including the final partial group.
        require_status(client, &values, Ok(()))?;
        // Then: a failure in the final slot cannot disappear at any level.
        values[count - 1] = STATUS_NONFINITE;
        require_status(
            client,
            &values,
            Err(OptimizerStepError::NonFinite("ordered status control")),
        )?;
        if count > 1 {
            // An earlier larger code wins; min(code) would return the wrong error.
            values[0] = STATUS_INVALID_DOMAIN;
            require_status(
                client,
                &values,
                Err(OptimizerStepError::InvalidNumericDomain(
                    "ordered status control",
                )),
            )?;
            // Reverse the code ranking without changing logical precedence.
            values[0] = STATUS_NONFINITE;
            values[count - 1] = STATUS_INVALID_DOMAIN;
            require_status(
                client,
                &values,
                Err(OptimizerStepError::NonFinite("ordered status control")),
            )?;
        }
    }
    Ok(())
}

fn require_status(
    client: &Client,
    values: &[u64],
    expected: Result<(), OptimizerStepError>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut phase = PhaseStatus::for_count(client, values.len(), "ordered status control")?;
    phase.levels[0].tensor = upload_unsigned64(client, values);
    // The same production completion path reads exactly one u64, not all statuses.
    assert_eq!(phase.levels[phase.levels.len() - 1].tensor.shape()[0], 1);
    let batch = StatusBatch::default();
    phase.enqueue(client, &batch, "ordered status control");
    assert_eq!(batch.finish(client), expected);
    Ok(())
}

#[test]
fn should_refuse_unrepresentable_scratch_before_allocation()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: CPU client and an unrepresentable scratch count.
    // When: planning status scratch before allocation.
    // Then: extent unrepresentable error is returned.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    assert!(matches!(
        status_plan(&client, usize::MAX, "scratch overflow control"),
        Err(OptimizerStepError::ExtentUnrepresentable)
    ));
    Ok(())
}

#[test]
fn should_keep_exact_scalar_status_readback_extent() -> Result<(), Box<dyn std::error::Error>> {
    // Given: CPU client and an oversized status tensor queued on the shipping StatusBatch.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let status = upload_unsigned64(&client, &[STATUS_OK, STATUS_OK]);
    let batch = StatusBatch::default();
    batch.pending.borrow_mut().push(PendingStatus {
        final_tensor: status,
        operation: "status extent control",
    });
    // When: finishing the shipping StatusBatch with a mismatched scalar status readback extent.
    let observed = batch.finish(&client);
    // Then: byte count mismatch error is returned.
    assert_eq!(
        observed,
        Err(OptimizerStepError::ReadbackByteCountMismatch {
            role: "device status",
            expected: size_of::<u64>(),
            actual: 2 * size_of::<u64>(),
        })
    );
    Ok(())
}

#[test]
fn should_read_device_once_and_report_first_failure_in_launch_order_when_batching_statuses()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: three enqueued status phases where the second and third fail with different codes.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let batch = StatusBatch::default();
    let mut first = PhaseStatus::for_count(&client, 4, "first phase")?;
    first.levels[0].tensor = upload_unsigned64(&client, &[STATUS_OK; 4]);
    let mut second = PhaseStatus::for_count(&client, 300, "second phase")?;
    let mut second_values = vec![STATUS_OK; 300];
    second_values[299] = STATUS_INVALID_DOMAIN;
    second.levels[0].tensor = upload_unsigned64(&client, &second_values);
    let mut third = PhaseStatus::for_count(&client, 4, "third phase")?;
    third.levels[0].tensor = upload_unsigned64(&client, &[STATUS_NONFINITE; 4]);
    take_optimizer_status_reads();

    // When: all three phases enqueue summaries and the batch finishes once.
    first.enqueue(&client, &batch, "first phase");
    second.enqueue(&client, &batch, "second phase");
    third.enqueue(&client, &batch, "third phase");
    assert_eq!(take_optimizer_status_reads(), 0);
    let observed = batch.finish(&client);

    // Then: exactly one batched device readback executes and reports the earlier phase failure.
    assert_eq!(take_optimizer_status_reads(), 1);
    assert_eq!(
        observed,
        Err(OptimizerStepError::InvalidNumericDomain("second phase"))
    );
    Ok(())
}

#[test]
fn should_succeed_without_device_read_when_status_batch_is_empty()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: an empty StatusBatch with no queued phases.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let batch = StatusBatch::default();
    take_optimizer_status_reads();
    // When: finishing the empty batch.
    let observed = batch.finish(&client);
    // Then: finish succeeds immediately without flushing or reading back from the device.
    assert_eq!(observed, Ok(()));
    assert_eq!(take_optimizer_status_reads(), 0);
    Ok(())
}

#[test]
fn should_refuse_unknown_status_code_when_finishing_status_batch()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a scalar status buffer holding an unassigned numeric status code.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let batch = StatusBatch::default();
    batch.pending.borrow_mut().push(PendingStatus {
        final_tensor: upload_unsigned64(&client, &[99]),
        operation: "unknown status control",
    });
    // When: finishing the batch through shipping StatusBatch::finish.
    let observed = batch.finish(&client);
    // Then: an invalid-domain refusal labeled "device status" is returned.
    assert_eq!(
        observed,
        Err(OptimizerStepError::InvalidNumericDomain("device status"))
    );
    Ok(())
}

#[test]
fn should_label_flush_read_and_count_mismatch_with_first_phase_when_batch_transport_fails()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: batches each holding two queued phases ("first phase", "second phase").
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let two_phase_batch = || {
        let batch = StatusBatch::default();
        batch.pending.borrow_mut().push(PendingStatus {
            final_tensor: upload_unsigned64(&client, &[STATUS_OK]),
            operation: "first phase",
        });
        batch.pending.borrow_mut().push(PendingStatus {
            final_tensor: upload_unsigned64(&client, &[STATUS_OK]),
            operation: "second phase",
        });
        batch
    };
    // When: flush fails, read fails, or read returns fewer buffers than pending phases.
    let flush_err = two_phase_batch().finish_with(
        || Err("flush transport failure".to_owned()),
        |_| Err::<Vec<Vec<u8>>, _>("read should not run after flush failure".to_owned()),
    );
    let read_err = two_phase_batch().finish_with(
        || Ok(()),
        |_| Err::<Vec<Vec<u8>>, _>("read transport failure".to_owned()),
    );
    let mismatch_err =
        two_phase_batch().finish_with(|| Ok(()), |_| Ok(vec![STATUS_OK.to_le_bytes().to_vec()]));
    // Then: every transport failure reports the first pending phase's label and exact detail.
    assert_eq!(
        flush_err,
        Err(OptimizerStepError::Runtime {
            operation: "first phase",
            detail: "flush transport failure".to_owned(),
        })
    );
    assert_eq!(
        read_err,
        Err(OptimizerStepError::Runtime {
            operation: "first phase",
            detail: "read transport failure".to_owned(),
        })
    );
    assert_eq!(
        mismatch_err,
        Err(OptimizerStepError::Runtime {
            operation: "first phase",
            detail: "device status readback returned 1 buffers for 2 phases".to_owned(),
        })
    );
    Ok(())
}
