//! Shell-free executable protocol adapter for the rust_cubecl CubeCL engine.
//!
//! The backend-free request transport (strict JSON, the closed request envelope, declared-input
//! authentication, and create-once publication) uses the shared Rust contracts and runner-support
//! owners so both engines publish byte-identical protocol artifacts. Dispatch, execution resolution, verb semantics,
//! operation composition, and report outcomes are rust_cubecl-owned.

// Process entry and the operation failure classes every verb shares.
mod application;
mod operation_failure;
mod ordinary_session;
// Where CubeCL keeps its saved tuning choices: the harness-declared root when a store is named.
mod tuning_root;
#[cfg(test)]
#[path = "process/when_operation_failures_are_classified_tests.rs"]
mod when_operation_failures_are_classified_tests;

// Protocol: request semantics, dispatch, execution resolution, strict JSON and input authentication.
#[path = "process/protocol/artifact_authentication.rs"]
mod artifact_authentication;
#[path = "process/protocol/dispatch.rs"]
mod dispatch;
#[path = "process/protocol/execution_resolution.rs"]
mod execution_resolution;
#[path = "process/protocol/json_parser.rs"]
mod json_parser;
#[path = "process/protocol/request_error.rs"]
mod request_error;
#[path = "process/protocol/request_semantics.rs"]
mod request_semantics;
#[cfg(test)]
#[path = "process/protocol/request_test_support.rs"]
mod request_test_support;
#[cfg(test)]
#[path = "process/protocol/when_request_dispatch_is_exercised_tests.rs"]
mod when_request_dispatch_is_exercised_tests;

// Capabilities (`capabilities`): registry, admission, evidence, verification, refusal and residency.
#[path = "process/capability/capability_admission.rs"]
mod capability_admission;
#[path = "process/capability/capability_application.rs"]
mod capability_application;
#[path = "process/capability/capability_evidence.rs"]
mod capability_evidence;
#[path = "process/capability/capability_refusal.rs"]
mod capability_refusal;
#[path = "process/capability/capability_registry.rs"]
mod capability_registry;
#[path = "process/capability/capability_result.rs"]
mod capability_result;
#[path = "process/capability/capability_strict_scalar.rs"]
mod capability_strict_scalar;
#[path = "process/capability/capability_verification.rs"]
mod capability_verification;
#[path = "process/capability/resident_observation.rs"]
mod resident_observation;
#[path = "process/capability/runtime_adapter.rs"]
mod runtime_adapter;
#[path = "process/capability/training_state_residency.rs"]
mod training_state_residency;
#[cfg(test)]
#[path = "process/capability/when_capability_admission_is_decided_tests.rs"]
mod when_capability_admission_is_decided_tests;
#[cfg(test)]
#[path = "process/capability/when_capability_results_are_composed_tests.rs"]
mod when_capability_results_are_composed_tests;
#[cfg(test)]
#[path = "process/capability/when_strict_scalar_evidence_is_bound_tests.rs"]
mod when_strict_scalar_evidence_is_bound_tests;

// Initialization (`init`).
#[path = "process/initialization/initialization.rs"]
mod initialization;
#[path = "process/initialization/initialization_application.rs"]
mod initialization_application;
#[cfg(test)]
#[path = "process/initialization/when_initialization_is_prepared_tests.rs"]
mod when_initialization_is_prepared_tests;

// Graph operations (`forward`, `backward`, `backward-from-cache`, `dump-activations`).
#[path = "process/graph/backward_application.rs"]
mod backward_application;
#[path = "process/graph/backward_from_cache_application.rs"]
mod backward_from_cache_application;
#[path = "process/graph/backward_from_cache_request.rs"]
mod backward_from_cache_request;
#[path = "process/graph/backward_request.rs"]
mod backward_request;
#[path = "process/graph/cache_authority.rs"]
mod cache_authority;
#[path = "process/graph/dump_activations_application.rs"]
mod dump_activations_application;
#[path = "process/graph/forward_application.rs"]
mod forward_application;
#[path = "process/graph/forward_request.rs"]
mod forward_request;
#[path = "process/graph/forward_sequence.rs"]
mod forward_sequence;
#[path = "process/graph/graph_tensors.rs"]
mod graph_tensors;
#[cfg(test)]
#[path = "process/graph/when_backward_from_cache_is_admitted_tests.rs"]
mod when_backward_from_cache_is_admitted_tests;
#[cfg(test)]
#[path = "process/graph/when_backward_is_admitted_tests.rs"]
mod when_backward_is_admitted_tests;
#[cfg(test)]
#[path = "process/graph/when_cache_authority_is_admitted_tests.rs"]
mod when_cache_authority_is_admitted_tests;
#[cfg(test)]
#[path = "process/graph/when_graph_tensors_are_validated_tests.rs"]
mod when_graph_tensors_are_validated_tests;

// Optimizer application (`apply-optimizer`) and the optimizer transaction it shares with training.
#[path = "process/optimizer/apply_application.rs"]
mod apply_application;
#[path = "process/optimizer/apply_failure.rs"]
mod apply_failure;
#[path = "process/optimizer/apply_inputs.rs"]
mod apply_inputs;
#[path = "process/optimizer/apply_request.rs"]
mod apply_request;
#[path = "process/optimizer/optimizer_transaction.rs"]
mod optimizer_transaction;
#[path = "process/optimizer/phase_authority.rs"]
mod phase_authority;
#[path = "process/optimizer/update_evidence.rs"]
mod update_evidence;
#[cfg(test)]
#[path = "process/optimizer/when_apply_inputs_are_admitted_tests.rs"]
mod when_apply_inputs_are_admitted_tests;
#[cfg(test)]
#[path = "process/optimizer/when_optimizer_update_inputs_are_admitted_tests.rs"]
mod when_optimizer_update_inputs_are_admitted_tests;

// Training (`train-step`, `train`).
#[path = "process/training/resident_sequence.rs"]
mod resident_train;
#[path = "process/training/train_application.rs"]
mod train_application;
#[path = "process/training/train_request.rs"]
mod train_request;
#[path = "process/training/train_step_application.rs"]
mod train_step_application;
#[path = "process/training/train_step_request.rs"]
mod train_step_request;
#[cfg(test)]
#[path = "process/training/when_train_request_is_admitted_tests.rs"]
mod when_train_request_is_admitted_tests;
#[cfg(test)]
#[path = "process/training/when_train_step_request_is_admitted_tests.rs"]
mod when_train_step_request_is_admitted_tests;

// Neuron reset (`reset-neurons`).
#[path = "process/reset/reset_application.rs"]
mod reset_application;
#[path = "process/reset/reset_request.rs"]
mod reset_request;
#[cfg(test)]
#[path = "process/reset/when_reset_request_is_admitted_tests.rs"]
mod when_reset_request_is_admitted_tests;

// Parameter-generation authority and state lineage for state consumers.
#[path = "process/state/initial_state.rs"]
mod initial_state;
#[path = "process/state/last_reset_event.rs"]
mod last_reset_event;
#[path = "process/state/parameter_state.rs"]
mod parameter_state;
#[path = "process/state/state_report.rs"]
mod state_report;
#[cfg(test)]
#[path = "process/state/when_last_reset_event_is_bound_tests.rs"]
mod when_last_reset_event_is_bound_tests;
#[cfg(test)]
#[path = "process/state/when_parameter_state_is_adopted_tests.rs"]
mod when_parameter_state_is_adopted_tests;
#[cfg(test)]
#[path = "process/state/when_state_report_is_joined_tests.rs"]
mod when_state_report_is_joined_tests;

// Inspection (`inspect`).
#[path = "process/inspection/inspect_application.rs"]
mod inspect_application;
#[path = "process/inspection/inspect_cache.rs"]
mod inspect_cache;
#[path = "process/inspection/inspect_capture.rs"]
mod inspect_capture;
#[path = "process/inspection/inspect_capture_inventory.rs"]
mod inspect_capture_inventory;
#[path = "process/inspection/inspect_optimizer.rs"]
mod inspect_optimizer;
#[path = "process/inspection/inspect_record_inventory.rs"]
mod inspect_record_inventory;
#[path = "process/inspection/inspect_request.rs"]
mod inspect_request;
#[path = "process/inspection/inspect_snapshot_neighbors.rs"]
mod inspect_snapshot_neighbors;
#[cfg(test)]
#[path = "process/inspection/inspection_capture_test_support.rs"]
mod inspection_capture_test_support;
#[path = "process/inspection/inspection_evidence.rs"]
mod inspection_evidence;
#[path = "process/inspection/inspection_json.rs"]
mod inspection_json;
#[cfg(test)]
#[path = "process/inspection/when_inspection_application_is_exercised_tests.rs"]
mod when_inspection_application_is_exercised_tests;
#[cfg(test)]
#[path = "process/inspection/when_inspection_cache_is_consumed_tests.rs"]
mod when_inspection_cache_is_consumed_tests;
#[cfg(test)]
#[path = "process/inspection/when_inspection_capture_is_consumed_tests.rs"]
mod when_inspection_capture_is_consumed_tests;
#[cfg(test)]
#[path = "process/inspection/when_inspection_gradient_is_consumed_tests.rs"]
mod when_inspection_gradient_is_consumed_tests;
#[cfg(test)]
#[path = "process/inspection/when_inspection_inventory_is_joined_tests.rs"]
mod when_inspection_inventory_is_joined_tests;
#[cfg(test)]
#[path = "process/inspection/when_inspection_lineage_is_joined_tests.rs"]
mod when_inspection_lineage_is_joined_tests;
#[cfg(test)]
#[path = "process/inspection/when_inspection_optimizer_is_consumed_tests.rs"]
mod when_inspection_optimizer_is_consumed_tests;
#[cfg(test)]
#[path = "process/inspection/when_ordinary_inspection_is_requested_tests.rs"]
mod when_ordinary_inspection_is_requested_tests;

// Self-test (`selftest`).
#[path = "process/selftest/declared_selftest.rs"]
mod declared_selftest;
#[path = "process/selftest/selftest_application.rs"]
mod selftest_application;
#[path = "process/selftest/selftest_assets.rs"]
mod selftest_assets;
#[path = "process/selftest/selftest_case.rs"]
mod selftest_case;
#[path = "process/selftest/selftest_common.rs"]
mod selftest_common;
#[path = "process/selftest/selftest_execution.rs"]
mod selftest_execution;
#[path = "process/selftest/selftest_fixture.rs"]
mod selftest_fixture;
#[path = "process/selftest/selftest_graph.rs"]
mod selftest_graph;
#[path = "process/selftest/selftest_optimizer.rs"]
mod selftest_optimizer;

// Snapshot provenance: producer reports and bindings, and snapshot projections.
#[path = "process/snapshot/gradient_snapshot.rs"]
mod gradient_snapshot;
#[path = "process/snapshot/producer_bindings.rs"]
mod producer_bindings;
#[path = "process/snapshot/producer_report.rs"]
mod producer_report;
#[path = "process/snapshot/snapshot_inventory.rs"]
mod snapshot_inventory;
#[path = "process/snapshot/snapshot_json.rs"]
mod snapshot_json;
#[cfg(test)]
#[path = "process/snapshot/snapshot_lineage_test_support.rs"]
mod snapshot_lineage_test_support;
#[path = "process/snapshot/snapshot_producer.rs"]
mod snapshot_producer;
#[cfg(test)]
#[path = "process/snapshot/when_gradient_snapshot_is_joined_tests.rs"]
mod when_gradient_snapshot_is_joined_tests;

// Artifact publication and report envelopes.
#[path = "process/publication/artifact_publication.rs"]
mod artifact_publication;
#[path = "process/publication/artifact_publication_plan.rs"]
mod artifact_publication_plan;
#[path = "process/publication/outcome_report.rs"]
mod outcome_report;
#[path = "process/publication/verb_publication.rs"]
mod verb_publication;
#[cfg(test)]
#[path = "process/publication/when_outcome_reports_are_composed_tests.rs"]
mod when_outcome_reports_are_composed_tests;
#[cfg(test)]
#[path = "process/publication/when_verb_publication_is_exercised_tests.rs"]
mod when_verb_publication_is_exercised_tests;

#[cfg(all(test, feature = "hip"))]
use crate::canonical_comparison;
use kamerton_contracts::v1::request_schema;

pub use application::run_process_with_source;
pub use artifact_publication::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationReceipt,
    ArtifactPublicationSource, publish_artifacts,
};
pub use artifact_publication_plan::ArtifactPublicationPlan;
pub use dispatch::{DispatchRoute, DispatchSelection, dispatch};
use kamerton_contracts::v1::{EngineRequest, canonicalize_protocol_json};
pub use kamerton_host_runner::request_roles::{ExecutionIdentityField, RequestDispatchError};
pub use request_error::{RequestParseError, RequestParseFailureClass};

/// Largest request envelope admitted by this implementation.
const MAXIMUM_REQUEST_BYTE_COUNT: usize = 16 * 1024 * 1024;

/// Parses one bounded strict-JSON request into the closed version-one protocol DTO.
///
/// This operation validates only JSON syntax and the closed request-envelope schema. It does
/// not dispatch a verb, resolve an execution route, read artifacts, or publish outputs.
///
/// # Errors
///
/// Returns a typed format refusal for malformed bytes, duplicate members, excessive nesting, or
/// nonfinite numbers. Returns a typed usage refusal for missing, unknown, or mistyped schema
/// fields. Artifact and execution semantics remain owned by later runner operations.
pub fn parse_request(bytes: &[u8]) -> Result<EngineRequest, RequestParseError> {
    parse_request_document(bytes).map(|document| document.request)
}

struct ParsedRequestDocument {
    request: EngineRequest,
}

fn parse_request_document(bytes: &[u8]) -> Result<ParsedRequestDocument, RequestParseError> {
    if bytes.is_empty() || bytes.len() > MAXIMUM_REQUEST_BYTE_COUNT {
        return Err(RequestParseError::Format(
            "request bytes must be nonempty and within the implementation bound",
        ));
    }
    let value = json_parser::parse_json(bytes)?;
    canonicalize_protocol_json(&value).map_err(|_| {
        RequestParseError::Format("request is outside the canonical protocol JSON domain")
    })?;
    let request = request_schema::parse_request_envelope(value)?;
    Ok(ParsedRequestDocument { request })
}
