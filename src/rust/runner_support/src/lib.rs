//! Shared Rust protocol artifact authentication, create-once publication and invocation parsing.
//!
//! Engine facades supply their exact execution admission and reached-route identity. No numerical
//! work, dispatch fallback, device policy or engine implementation is selected here.
mod artifact_authentication;
mod artifact_publication;
mod artifact_publication_bytes;
mod artifact_publication_path;
mod artifact_publication_plan;
mod artifact_publication_store;
mod artifact_report_binding;
mod invocation;
mod ordinary_process;
mod ordinary_route;
/// Ordinary process-session framing and custody; numerical execution remains engine-owned.
pub mod ordinary_session;
mod report_publication;
mod request;
pub use report_publication::{
    CompilerSelectionEvidence, NonResultErrorOutcome, PublishedMember, capability_refusal_report,
    compiler_selection_evidence, declared_member_reference, declared_member_reference_with_sha256,
    failure_provenance, hip_compiler_selection_evidence, member_reference,
    member_reference_with_sha256, member_references, non_result_error_report,
    publish_success_hashed_members, publish_success_members, publish_usage_refusal, success_report,
};
mod retained_cas;
pub use request::{
    MAXIMUM_REQUEST_BYTE_COUNT, ParsedRequestDocument, parse_process_request, parse_request,
    parse_request_document, read_bounded_request, read_process_request, request_process_exit,
};
mod snapshot_producer;
mod source_context;
pub mod strict_scalar_assessment;
pub use snapshot_producer::{
    SnapshotProducerFile, SnapshotProducerRecord, SnapshotProducerToolchainEntry,
};

pub use artifact_authentication::{
    ArtifactAuthenticationError, AuthenticatedInputs, InputCapturePolicy, authenticate_input,
    authenticate_inputs, authenticate_inputs_with_policy, authenticate_memory_input,
    authenticate_memory_inputs, authenticate_memory_inputs_with_policy, producer_identity,
};
pub use artifact_publication::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationReceipt,
    ArtifactPublicationSource, publish_artifacts,
};
pub use artifact_publication_plan::{
    ArtifactPublicationPlan, is_artifact_name, is_contract_id, is_declared_path, is_media_type,
};
pub use artifact_report_binding::parse_byte_count;
pub use invocation::{InvocationError, ProcessFailure, RunnerInvocation, process_invocation_exit};
pub use ordinary_process::{
    OrdinaryRequest, OrdinaryRoutes, ordinary_process_exit, run_process_or_session,
    run_session_or_ordinary_invocation,
};
pub use ordinary_route::{
    OrdinaryRoute, OrdinaryRouteRules, OrdinarySelection, is_ordinary_verb, select_ordinary_route,
};
pub use retained_cas::{
    RetainedCas, answer_directory, read_current_golden_artifact, read_current_golden_case,
    read_retained_cas_reference, read_retained_manifest, read_selftest_inventory, retained_array,
    retained_field, retained_json, retained_text,
};
pub use source_context::{
    SourceContext, is_git_source_identity, is_source_input_paths, is_source_record,
};
// Native engines only: a WebAssembly host has no file system to keep saved choices in.
#[cfg(not(target_family = "wasm"))]
mod tuning_store;
#[cfg(not(target_family = "wasm"))]
pub use tuning_store::{
    TUNING_STORE_VARIABLE, TuningStoreError, configure_declared_tuning_root,
    prepare_declared_tuning_root,
};

/// Exact engine reached-route prefix and its ordinary execution-identity admission predicate.
pub type PublicationEngineBinding<'a> = (
    &'a str,
    fn(&kamerton_contracts::v1::ExecutionConfiguration) -> bool,
);

#[cfg(any(test, feature = "test-support"))]
pub mod artifact_publication_typed_test_support;
#[cfg(any(test, feature = "test-support"))]
pub use request::private_selftest_request;
#[cfg(test)]
mod when_artifact_publication_plan_is_resolved_tests;
#[cfg(test)]
mod when_artifact_streams_are_staged_tests;
#[cfg(test)]
mod when_artifacts_are_published_tests;
#[cfg(test)]
mod when_memory_inputs_are_authenticated_tests;

/// Platform-neutral output values and declared-role validation.
pub mod memory;
/// Versioned byte transport shared by in-memory engine hosts.
pub mod memory_envelope;
