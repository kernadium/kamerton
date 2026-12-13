//! Refusals at the native kernel's validated memory and arithmetic boundary.

/// Failure before publishing a partial operator result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelError {
    /// A dimension is zero or the requested contraction dimensions differ.
    InvalidShape,
    /// Checked tensor or partition address arithmetic overflowed.
    AddressOverflow,
    /// A tensor view does not fit within its borrowed storage.
    StorageExtent,
    /// The caller supplied zero workers or an invalid kernel geometry.
    InvalidExecution,
    /// A numerical operand or resulting value is nonfinite.
    NonFinite,
    /// A required owned workspace could not be allocated.
    Allocation,
    /// The explicit pool could not start its requested workers.
    WorkerStart,
    /// A scoped worker job or worker shutdown failed after all work was joined.
    WorkerFailure,
}

impl core::fmt::Display for KernelError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "native kernel refused: {self:?}")
    }
}

impl std::error::Error for KernelError {}
