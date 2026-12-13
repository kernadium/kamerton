//! Diagnostics: engine-owned capture of forward and retained reverse diagnostic values.

pub(super) mod diagnostic_capture;
pub(super) mod diagnostic_snapshot;
pub(super) mod reverse_diagnostic;
#[cfg(test)]
pub(super) mod when_diagnostic_stores_are_captured_tests;
#[cfg(test)]
pub(super) mod when_reverse_diagnostics_are_retained_tests;
