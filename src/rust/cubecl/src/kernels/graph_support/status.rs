//! Deterministic device-side status checks for resident binary32 and bfloat16-encoded tensors.
//!
//! Each cube scans contiguous tiles of `cube_width * ITEMS_PER_UNIT` elements with unit-stride
//! coalesced loads across its lanes, then reduces the cube's smallest failing index in shared
//! memory with every lane reaching every barrier. Further launches reduce cube entries the same
//! way until one scalar remains. Minimum over `u64` is associative and exact, so the reported
//! first failing index does not depend on launch width, grid stride, or warp execution order.
//!
//! A graph pass launches its checks into one [`PassStatus`] and reads them all once, when it
//! finishes: one wait for the device per pass, not one per operation.

use std::cell::RefCell;

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use half::bf16;

use crate::{CubeClGraphError, CubeClGraphStage};

use super::flush;

#[path = "status/kernels.rs"]
mod kernels;
use kernels::{StatusLaunchGeometry, first_failure_per_cube_kernel, smallest_per_cube_kernel};

#[cfg(test)]
#[path = "status/when_resident_status_is_checked_tests.rs"]
mod when_resident_status_is_checked_tests;

#[cfg(test)]
thread_local! {
    /// Status reads on this thread, for tests that count one read per pass.
    static STATUS_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns and resets the number of status reads on this thread.
#[cfg(test)]
pub(crate) fn take_status_reads() -> usize {
    STATUS_READS.with(|reads| reads.replace(0))
}

const STATUS_NOT_FOUND: u64 = u64::MAX;

/// The predicate one status check applies to every element of its tensor.
#[derive(Clone, Copy)]
enum StatusScan {
    FiniteBinary32,
    FiniteBfloat16,
    FiniteBfloat16Bits,
    Positive,
}

impl StatusScan {
    /// The finite scan of a resident tensor's storage.
    fn finite(tensor: &TensorHandle) -> Result<Self, CubeClGraphError> {
        if tensor.dtype == f32::elem_type_native() {
            Ok(Self::FiniteBinary32)
        } else if tensor.dtype == bf16::elem_type_native() {
            Ok(Self::FiniteBfloat16)
        } else if tensor.dtype == u16::elem_type_native() {
            Ok(Self::FiniteBfloat16Bits)
        } else {
            Err(CubeClGraphError::Runtime {
                operation: "resident finite-status dtype",
                detail: format!("unsupported resident storage {}", tensor.dtype),
            })
        }
    }

    /// The refusal of a check whose first failing element is at `index`.
    fn refusal(self, stage: CubeClGraphStage, index: usize) -> CubeClGraphError {
        match self {
            Self::Positive => {
                CubeClGraphError::NonPositiveSoftmaxDenominator { batch_index: index }
            }
            Self::FiniteBinary32 | Self::FiniteBfloat16 | Self::FiniteBfloat16Bits => {
                CubeClGraphError::NonFiniteMaterialized { stage, index }
            }
        }
    }
}

/// The status checks one graph pass has launched and not yet read.
///
/// Finishing the pass reads them all at once and reports the first failure in launch order: the
/// error the same checks give when each is read on its own, after one wait for the device instead
/// of one per check. Scratch an operation must keep until its check is read stays retained here.
#[derive(Default)]
pub(crate) struct PassStatus {
    launched: RefCell<Vec<LaunchedCheck>>,
    retained: RefCell<Vec<TensorHandle>>,
}

/// One launched check: its one-entry device result and how to read it.
struct LaunchedCheck {
    result: TensorHandle,
    stage: CubeClGraphStage,
    scan: StatusScan,
}

impl PassStatus {
    /// Launches the search for the first element of `tensor` that is not finite.
    pub(crate) fn check_finite(
        &self,
        client: &Client,
        tensor: &TensorHandle,
        stage: CubeClGraphStage,
    ) -> Result<(), CubeClGraphError> {
        self.launch(client, tensor, stage, StatusScan::finite(tensor)?)
    }

    /// Launches the search for the first element of `tensor` that is not positive.
    pub(crate) fn check_positive(
        &self,
        client: &Client,
        tensor: &TensorHandle,
        stage: CubeClGraphStage,
    ) -> Result<(), CubeClGraphError> {
        self.launch(client, tensor, stage, StatusScan::Positive)
    }

    /// Keeps `scratch` allocated until the pass's checks have been read.
    pub(crate) fn retain(&self, scratch: TensorHandle) {
        self.retained.borrow_mut().push(scratch);
    }

    /// Waits for the device once, reads every launched check, and reports the first failure in
    /// launch order.
    pub(crate) fn finish(self, client: &Client) -> Result<(), CubeClGraphError> {
        self.read_launched(client)
    }

    /// Reads the checks launched so far, as [`Self::finish`] does, and keeps the pass open. A
    /// pass calls it before it reads a result to the host, so an earlier failed check is reported
    /// first. The read checks and the retained scratch are released.
    pub(crate) fn read_launched(&self, client: &Client) -> Result<(), CubeClGraphError> {
        let launched = self.launched.take();
        if launched.is_empty() {
            return Ok(());
        }
        flush(client, "graph status flush")?;
        let handles = launched
            .iter()
            .map(|check| check.result.handle.clone())
            .collect();
        let results = client
            .read(handles)
            .map_err(|error| CubeClGraphError::Runtime {
                operation: "graph status readback",
                detail: error.to_string(),
            })?;
        #[cfg(test)]
        STATUS_READS.with(|reads| reads.set(reads.get() + 1));
        self.retained.borrow_mut().clear();
        if results.len() != launched.len() {
            return Err(CubeClGraphError::Runtime {
                operation: "graph status readback",
                detail: format!("{} results for {} checks", results.len(), launched.len()),
            });
        }
        for (check, bytes) in launched.iter().zip(&results) {
            if let Some(index) = decode_status(bytes, check.stage)? {
                return Err(check.scan.refusal(check.stage, index));
            }
        }
        Ok(())
    }

    /// Launches every level of one search; earlier levels stay retained until the read.
    fn launch(
        &self,
        client: &Client,
        tensor: &TensorHandle,
        stage: CubeClGraphStage,
        scan: StatusScan,
    ) -> Result<(), CubeClGraphError> {
        self.launch_capped(client, tensor, stage, scan, None)
    }

    fn launch_capped(
        &self,
        client: &Client,
        tensor: &TensorHandle,
        stage: CubeClGraphStage,
        scan: StatusScan,
        max_cubes_cap: Option<usize>,
    ) -> Result<(), CubeClGraphError> {
        let element_count = tensor
            .shape()
            .iter()
            .try_fold(1_usize, |count, dimension| count.checked_mul(*dimension))
            .ok_or(CubeClGraphError::DispatchGridOutOfRange {
                stage,
                element_count: usize::MAX,
            })?;
        if element_count == 0 {
            return Ok(());
        }
        let geometry = StatusLaunchGeometry::resolve(client, stage, element_count, max_cubes_cap)?;
        let mut count = geometry.entry_count();
        let mut result = status_entries(client, stage, count)?;
        launch_scan(client, tensor, &result, geometry, scan);
        while count > 1 {
            let next = StatusLaunchGeometry::resolve(client, stage, count, max_cubes_cap)?;
            let next_count = if next.entry_count() == count {
                1
            } else {
                next.entry_count()
            };
            let reduce_geometry = StatusLaunchGeometry {
                cube_width: next.cube_width,
                items_per_unit: next.items_per_unit,
                cube_count: next_count as u32,
            };
            let smallest = status_entries(client, stage, next_count)?;
            smallest_per_cube_kernel::launch(
                client,
                reduce_geometry.cube_count(),
                reduce_geometry.cube_dimension(),
                result.clone().into_arg(),
                smallest.clone().into_arg(),
                reduce_geometry.cube_width,
                reduce_geometry.items_per_unit,
            );
            self.retain(std::mem::replace(&mut result, smallest));
            count = next_count;
        }
        self.launched.borrow_mut().push(LaunchedCheck {
            result,
            stage,
            scan,
        });
        Ok(())
    }
}

/// Checks that every element of `tensor` is finite, as a pass of one check.
#[cfg(test)]
pub(crate) fn validate_finite_resident(
    client: &Client,
    tensor: &TensorHandle,
    stage: CubeClGraphStage,
) -> Result<(), CubeClGraphError> {
    let status = PassStatus::default();
    status.check_finite(client, tensor, stage)?;
    status.finish(client)
}

/// Checks finiteness with an explicit grid-cube cap so tests exercise multi-tile grid-stride loops.
#[cfg(test)]
pub(crate) fn validate_finite_resident_capped(
    client: &Client,
    tensor: &TensorHandle,
    stage: CubeClGraphStage,
    max_cubes_cap: usize,
) -> Result<(), CubeClGraphError> {
    let status = PassStatus::default();
    status.launch_capped(
        client,
        tensor,
        stage,
        StatusScan::finite(tensor)?,
        Some(max_cubes_cap),
    )?;
    status.finish(client)
}

/// Checks that every element of `tensor` is positive, as a pass of one check.
#[cfg(test)]
pub(crate) fn validate_positive_resident(
    client: &Client,
    tensor: &TensorHandle,
    stage: CubeClGraphStage,
) -> Result<(), CubeClGraphError> {
    let status = PassStatus::default();
    status.check_positive(client, tensor, stage)?;
    status.finish(client)
}

fn launch_scan(
    client: &Client,
    tensor: &TensorHandle,
    entries: &TensorHandle,
    geometry: StatusLaunchGeometry,
    scan: StatusScan,
) {
    let bfloat16_bits = matches!(scan, StatusScan::FiniteBfloat16Bits);
    let fails_unless_positive = matches!(scan, StatusScan::Positive);
    match scan {
        StatusScan::FiniteBinary32 | StatusScan::Positive => {
            first_failure_per_cube_kernel::launch::<f32>(
                client,
                geometry.cube_count(),
                geometry.cube_dimension(),
                tensor.clone().into_arg(),
                entries.clone().into_arg(),
                geometry.cube_width,
                geometry.items_per_unit,
                bfloat16_bits,
                fails_unless_positive,
            );
        }
        StatusScan::FiniteBfloat16 => first_failure_per_cube_kernel::launch::<bf16>(
            client,
            geometry.cube_count(),
            geometry.cube_dimension(),
            tensor.clone().into_arg(),
            entries.clone().into_arg(),
            geometry.cube_width,
            geometry.items_per_unit,
            bfloat16_bits,
            fails_unless_positive,
        ),
        StatusScan::FiniteBfloat16Bits => first_failure_per_cube_kernel::launch::<u16>(
            client,
            geometry.cube_count(),
            geometry.cube_dimension(),
            tensor.clone().into_arg(),
            entries.clone().into_arg(),
            geometry.cube_width,
            geometry.items_per_unit,
            bfloat16_bits,
            fails_unless_positive,
        ),
    }
}

fn status_entries(
    client: &Client,
    stage: CubeClGraphStage,
    count: usize,
) -> Result<TensorHandle, CubeClGraphError> {
    let byte_count = count.checked_mul(size_of::<u64>()).ok_or(
        CubeClGraphError::AllocationByteCountOutOfRange {
            stage,
            element_count: count,
        },
    )?;
    Ok(TensorHandle::new_contiguous(
        vec![count],
        client.empty(byte_count),
        u64::elem_type_native(),
    ))
}

fn decode_status(bytes: &[u8], stage: CubeClGraphStage) -> Result<Option<usize>, CubeClGraphError> {
    if bytes.len() != size_of::<u64>() {
        return Err(CubeClGraphError::ReadbackByteCountMismatch {
            stage,
            expected: size_of::<u64>(),
            actual: bytes.len(),
        });
    }
    let status = u64::from_bytes(bytes)[0];
    if status == STATUS_NOT_FOUND {
        Ok(None)
    } else {
        usize::try_from(status)
            .map(Some)
            .map_err(|_| CubeClGraphError::DispatchGridOutOfRange {
                stage,
                element_count: usize::MAX,
            })
    }
}
