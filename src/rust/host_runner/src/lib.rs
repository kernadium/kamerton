//! Shared runner-owned composition over separate host parameter and optimizer ports.

pub use kamerton_configuration as configuration;
pub use kamerton_determinism as random_number_generation;
pub mod gradient_source;
pub mod initialization;
pub mod memory_batch;
pub mod operation_error;
pub mod ordinary_session;
pub mod parameter_adapters;
pub mod parameter_state;
pub mod producer_report;
pub mod producer_train;
pub mod report_value;
pub mod request_reset_history;
pub mod request_roles;
pub mod reset_selection;
pub mod resident_forward_evidence;
pub mod selftest;
pub mod strict_scalar_assessment;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod training_freeze;
pub mod training_state;
pub mod update_evidence;
pub mod worker_count;
