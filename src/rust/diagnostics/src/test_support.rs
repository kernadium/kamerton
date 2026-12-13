//! Shared construction support used only by this crate's unit tests.

pub(crate) use kamerton_configuration::test_support::initialization_record;

// The shared exact configuration fixture is guarded by diagnostic inspection tests.
pub(crate) const TRAINING: &[u8] =
    kamerton_configuration::test_support::golden_configuration::ADAMW32_MSE.as_bytes();
