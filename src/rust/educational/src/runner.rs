//! Executable-protocol parsing, semantic dispatch, and control owned by the educational runner.
//!
//! Files are grouped by verb or topic into module folders below `runner/`, each named for its
//! verb or topic.

// Process entry, request semantics, shared parameter state and the runner's error projection.
mod application;
mod operation_error;
mod ordinary_session;
mod parameter_state;
mod request_semantics;

mod protocol;

mod capability;

// Initialization (`init`).
mod initialization;

mod forward;

// Backward, cached backward and activation dumps (`backward`, `backward-from-cache`,
mod backward;

mod optimizer;

mod training;

mod reset;

mod selftest;

mod snapshot;

mod publication;

// Diagnostics bridges between engine-owned values and the read-only diagnostics ports.
mod diagnostic_capture;
mod diagnostic_snapshot;

// Rust-family test support shared outside this crate.
#[cfg(test)]
#[path = "../../test_support/canonical_comparison.rs"]
mod canonical_comparison;

pub use application::run_process_with_source;
pub use diagnostic_capture::capture_diagnostics;
pub use diagnostic_snapshot::EducationalDiagnosticSnapshot;
use kamerton_contracts::v1::{self as json_parser, request_schema};
pub use kamerton_contracts::v1::{RequestParseError, RequestParseFailureClass};
use kamerton_runner_support as artifact_authentication;
pub use kamerton_runner_support::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationPlan,
    ArtifactPublicationReceipt, ArtifactPublicationSource,
};
pub use optimizer::native_optimizer::apply_native_optimizer;
pub use optimizer::native_optimizer_error::NativeOptimizerError;
pub use optimizer::native_optimizer_gradients::{
    NativeOptimizerGradients, evaluate_optimizer_gradients,
};
pub use optimizer::optimizer_diagnostic_capture::{
    EducationalOptimizerDiagnosticSnapshot, capture_optimizer_diagnostics,
};
pub use protocol::cancellation::{
    OrderedBatchCancellationReceipt, OrderedBatchCancellationSource, cancel,
};
pub use protocol::dispatch::{DispatchRoute, DispatchSelection, dispatch};
pub use protocol::dispatch_error::{ExecutionIdentityField, RequestDispatchError};
pub use protocol::ordered_batch::{
    OrderedBatchError, OrderedBatchItem, OrderedBatchItemDisposition, OrderedBatchItemId,
    OrderedBatchItemOutcome, OrderedBatchItemResult, OrderedBatchResult, run_ordered_batch,
};
pub use publication::artifact_publication::publish_artifacts;

#[cfg(test)]
use kamerton_runner_support::MAXIMUM_REQUEST_BYTE_COUNT;
pub use kamerton_runner_support::parse_request;

#[path = "runner/memory/memory_envelope.rs"]
pub mod memory_envelope;
#[path = "runner/memory/memory_execution.rs"]
mod memory_execution;
pub use memory_execution::{MemoryOutput, MemoryRefusal, execute_in_memory};
#[path = "runner/memory/memory_session.rs"]
mod memory_session;
pub use memory_envelope::execute_envelope;
pub use memory_session::MemoryTrainingSession;
#[cfg(test)]
#[path = "runner/memory/memory_request_test_support.rs"]
mod memory_request_test_support;
#[cfg(test)]
#[path = "runner/memory/when_memory_envelopes_are_executed_tests.rs"]
mod when_memory_envelopes_are_executed_tests;
#[cfg(test)]
#[path = "runner/memory/when_memory_sessions_are_advanced_tests.rs"]
mod when_memory_sessions_are_advanced_tests;
#[cfg(test)]
#[path = "runner/memory/when_requests_are_executed_in_memory_tests.rs"]
mod when_requests_are_executed_in_memory_tests;
#[cfg(test)]
#[path = "runner/memory/when_the_memory_route_is_judged_tests.rs"]
mod when_the_memory_route_is_judged_tests;
#[cfg(test)]
#[path = "runner/memory/when_training_requests_are_executed_in_memory_tests.rs"]
mod when_training_requests_are_executed_in_memory_tests;
