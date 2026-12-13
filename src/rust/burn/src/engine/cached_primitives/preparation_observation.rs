//! Thread-local observations of actual compute preparation and Flex weight-conversion boundaries.

use std::cell::Cell;

std::thread_local! {
    static COUNTS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    static FLEX_WEIGHT_WIDENINGS: Cell<u64> = const { Cell::new(0) };
}

pub(super) fn matrix() {
    COUNTS.with(|counts| {
        let (matrices, vectors) = counts.get();
        counts.set((matrices + 1, vectors));
    });
}

pub(super) fn vector() {
    COUNTS.with(|counts| {
        let (matrices, vectors) = counts.get();
        counts.set((matrices, vectors + 1));
    });
}

pub(in crate::engine) fn counts() -> (u64, u64) {
    COUNTS.with(Cell::get)
}

pub(in crate::engine) fn flex_weight(dtype: burn::tensor::DType) {
    if dtype != burn::tensor::DType::F32 {
        FLEX_WEIGHT_WIDENINGS.with(|count| count.set(count.get() + 1));
    }
}

pub(in crate::engine) fn take_flex_weight_widenings() -> u64 {
    FLEX_WEIGHT_WIDENINGS.with(|count| count.replace(0))
}
