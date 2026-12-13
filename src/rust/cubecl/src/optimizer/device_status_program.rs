//! Ordered integer summaries preserve the optimizer's first logical failure.

use cubecl::prelude::*;

pub(crate) const STATUS_OK: u64 = 0;
pub(crate) const STATUS_NONFINITE: u64 = 1;
pub(crate) const STATUS_INVALID_DOMAIN: u64 = 2;
pub(crate) const STATUS_UPDATE_COUNT_EXHAUSTED: u64 = 3;
/// Each summary examines this many consecutive statuses, independently of launch width.
pub(crate) const STATUS_SUMMARY_SIZE: usize = 256;

#[cube(launch)]
pub(crate) fn summarize_status_kernel(statuses: &Tensor<u64>, summaries: &mut Tensor<u64>) {
    let summary = ABSOLUTE_POS;
    if summary >= summaries.len() {
        terminate!();
    }
    let start = summary * STATUS_SUMMARY_SIZE;
    let remaining = statuses.len() - start;
    let count = if remaining < STATUS_SUMMARY_SIZE {
        remaining
    } else {
        STATUS_SUMMARY_SIZE
    };
    summaries[summary] = STATUS_OK;
    for offset in 0..count {
        let status = statuses[start + offset];
        if status != STATUS_OK {
            summaries[summary] = status;
            terminate!();
        }
    }
}
