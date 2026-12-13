//! Private ordered status storage and batched completion for resident optimizer phases.

use std::cell::RefCell;

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::engine::completion::CubeClCompletionSlot;
use crate::launch_geometry::{GeometryError, LaunchGeometry};
use crate::optimizer::OptimizerStepError;
use crate::optimizer::device_status_program::{
    STATUS_INVALID_DOMAIN, STATUS_NONFINITE, STATUS_OK, STATUS_SUMMARY_SIZE,
    STATUS_UPDATE_COUNT_EXHAUSTED, summarize_status_kernel,
};

#[cfg(test)]
mod when_phase_status_is_summarized_tests;

#[cfg(test)]
thread_local! {
    static OPTIMIZER_STATUS_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn take_optimizer_status_reads() -> usize {
    OPTIMIZER_STATUS_READS.with(|reads| reads.replace(0))
}

struct StatusLevel {
    tensor: TensorHandle,
    geometry: LaunchGeometry,
}

struct PendingStatus {
    final_tensor: TensorHandle,
    operation: &'static str,
}

/// Batched optimizer-phase scalar status summaries flushed and read back in one device sync.
#[derive(Default)]
pub(super) struct StatusBatch {
    pending: RefCell<Vec<PendingStatus>>,
}

impl StatusBatch {
    #[cfg(test)]
    pub(super) fn finish(&self, client: &Client) -> Result<(), OptimizerStepError> {
        self.finish_with_completion(client, &CubeClCompletionSlot::default())
    }

    pub(super) fn finish_with_completion(
        &self,
        client: &Client,
        completion: &CubeClCompletionSlot,
    ) -> Result<(), OptimizerStepError> {
        self.finish_with(
            || client.flush().map_err(|error| error.to_string()),
            |handles| {
                let results = completion.read_handles(client, handles)?;
                #[cfg(test)]
                OPTIMIZER_STATUS_READS.with(|reads| reads.set(reads.get() + 1));
                Ok(results)
            },
        )
    }

    fn finish_with<B: std::ops::Deref<Target = [u8]>>(
        &self,
        flush: impl FnOnce() -> Result<(), String>,
        read: impl FnOnce(Vec<cubecl::server::Handle>) -> Result<Vec<B>, String>,
    ) -> Result<(), OptimizerStepError> {
        let pending = self.pending.take();
        if pending.is_empty() {
            return Ok(());
        }
        let first_operation = pending[0].operation;
        flush().map_err(|detail| OptimizerStepError::Runtime {
            operation: first_operation,
            detail,
        })?;
        let handles = pending
            .iter()
            .map(|entry| entry.final_tensor.handle.clone())
            .collect();
        let results = read(handles).map_err(|detail| OptimizerStepError::Runtime {
            operation: first_operation,
            detail,
        })?;
        if results.len() != pending.len() {
            return Err(OptimizerStepError::Runtime {
                operation: first_operation,
                detail: format!(
                    "device status readback returned {} buffers for {} phases",
                    results.len(),
                    pending.len()
                ),
            });
        }
        for (entry, bytes) in pending.iter().zip(&results) {
            decode_status_bytes(bytes, entry.operation)?;
        }
        Ok(())
    }
}

/// Per-phase status reduction buffers; intermediate levels release once queued on the stream.
pub(super) struct PhaseStatus {
    levels: Vec<StatusLevel>,
}

impl PhaseStatus {
    pub(super) fn new(
        client: &Client,
        tensor: &TensorHandle,
        operation: &'static str,
    ) -> Result<Self, OptimizerStepError> {
        let count = tensor
            .shape()
            .iter()
            .try_fold(1_usize, |count, dimension| count.checked_mul(*dimension));
        Self::for_count(
            client,
            count.ok_or(OptimizerStepError::ExtentUnrepresentable)?,
            operation,
        )
    }

    fn for_count(
        client: &Client,
        count: usize,
        operation: &'static str,
    ) -> Result<Self, OptimizerStepError> {
        let plan = status_plan(client, count, operation)?;
        let mut levels = Vec::new();
        levels
            .try_reserve_exact(plan.len())
            .map_err(|_| OptimizerStepError::AllocationFailed)?;
        for (count, byte_count, geometry) in plan {
            levels.push(StatusLevel {
                tensor: TensorHandle::new_contiguous(
                    vec![count],
                    client.empty(byte_count),
                    u64::elem_type_native(),
                ),
                geometry,
            });
        }
        Ok(Self { levels })
    }

    pub(super) fn geometry(&self) -> LaunchGeometry {
        self.levels[0].geometry
    }

    pub(super) fn tensor(&self) -> &TensorHandle {
        &self.levels[0].tensor
    }

    /// Launches the summary reduction tree and appends the scalar status to `batch` without syncing.
    pub(super) fn enqueue(self, client: &Client, batch: &StatusBatch, operation: &'static str) {
        for pair in self.levels.windows(2) {
            let current = &pair[0];
            let next = &pair[1];
            summarize_status_kernel::launch(
                client,
                CubeCount::Static(next.geometry.cube_count(), 1, 1),
                CubeDim::new_1d(next.geometry.resolved_width()),
                current.tensor.clone().into_arg(),
                next.tensor.clone().into_arg(),
            );
        }
        let mut levels = self.levels;
        if let Some(final_level) = levels.pop() {
            batch.pending.borrow_mut().push(PendingStatus {
                final_tensor: final_level.tensor,
                operation,
            });
        }
    }
}

fn status_plan(
    client: &Client,
    mut count: usize,
    operation: &'static str,
) -> Result<Vec<(usize, usize, LaunchGeometry)>, OptimizerStepError> {
    let mut plan = Vec::new();
    let mut total_bytes = 0_usize;
    loop {
        let byte_count = count
            .checked_mul(size_of::<u64>())
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        total_bytes = total_bytes
            .checked_add(byte_count)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        let geometry = phase_geometry(client, count, operation)?;
        plan.try_reserve(1)
            .map_err(|_| OptimizerStepError::AllocationFailed)?;
        plan.push((count, byte_count, geometry));
        if count == 1 {
            return Ok(plan);
        }
        count = count.div_ceil(STATUS_SUMMARY_SIZE);
    }
}

pub(super) fn phase_geometry(
    client: &Client,
    count: usize,
    operation: &'static str,
) -> Result<LaunchGeometry, OptimizerStepError> {
    LaunchGeometry::query(
        client,
        u64::try_from(count).map_err(|_| OptimizerStepError::ExtentUnrepresentable)?,
    )
    .map_err(|error| match error {
        GeometryError::ExtentUnrepresentable => OptimizerStepError::ExtentUnrepresentable,
        GeometryError::InvalidRuntimeLimits => OptimizerStepError::Runtime {
            operation,
            detail: "selected client reports a zero one-dimensional launch limit".to_owned(),
        },
    })
}

fn decode_status_bytes(bytes: &[u8], operation: &'static str) -> Result<(), OptimizerStepError> {
    if bytes.len() != size_of::<u64>() {
        return Err(OptimizerStepError::ReadbackByteCountMismatch {
            role: "device status",
            expected: size_of::<u64>(),
            actual: bytes.len(),
        });
    }
    match u64::from_bytes(bytes)[0] {
        STATUS_OK => Ok(()),
        STATUS_NONFINITE => Err(OptimizerStepError::NonFinite(operation)),
        STATUS_INVALID_DOMAIN => Err(OptimizerStepError::InvalidNumericDomain(operation)),
        STATUS_UPDATE_COUNT_EXHAUSTED => Err(OptimizerStepError::UpdateCountExhausted),
        _ => Err(OptimizerStepError::InvalidNumericDomain("device status")),
    }
}
