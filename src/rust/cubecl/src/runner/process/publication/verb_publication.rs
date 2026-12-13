//! Report-last publication of one verb's complete result set or classified refusal.

use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, FAILED_EXIT_CODE, FAILED_STATUS,
    IO_OR_FORMAT_ERROR_EXIT_CODE, IO_OR_FORMAT_ERROR_STATUS, NON_FINITE_EXIT_CODE,
    NON_FINITE_STATUS, OPERATION_NOT_IMPLEMENTED_REASON_CODE, ProtocolError, ProtocolJsonValue,
    SUCCESS_EXIT_CODE, USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE, USAGE_OR_CONFIGURATION_ERROR_STATUS,
};

use super::{
    ArtifactPublicationPlan, DispatchRoute,
    artifact_authentication::AuthenticatedInputs,
    capability_refusal,
    operation_failure::{OperationFailure, OperationFailureClass},
    outcome_report, publish_artifacts,
    snapshot_producer::SourceContext,
};
use crate::engine::CubeClRuntimeRoute;
use kamerton_runner_support::ProcessFailure;

/// The request, its digest and publication plan, its authenticated inputs and the resolved route
/// one prepared verb runs with.
#[derive(Clone, Copy)]
pub(super) struct VerbContext<'context> {
    pub(super) request: &'context EngineRequest,
    pub(super) request_sha256: &'context str,
    pub(super) plan: &'context ArtifactPublicationPlan,
    pub(super) authenticated: &'context AuthenticatedInputs,
    pub(super) runtime_route: CubeClRuntimeRoute,
    pub(super) source: Option<&'context SourceContext>,
}

/// One state-consuming verb being prepared: its context and the source state configuration it
/// has admitted, which a later refusal reports.
pub(super) struct StateVerb<'context> {
    pub(super) context: VerbContext<'context>,
    pub(super) admitted_source_configuration: Option<String>,
}

/// Output members of one successful operation: each declared output role with its bytes and
/// optional pre-computed SHA-256 digest.
pub(super) type PublishedMembers = Vec<kamerton_runner_support::PublishedMember<'static>>;

/// One prepared operation: its output members and report provenance, or its classified refusal.
pub(super) type PreparedOutcome = Result<(PublishedMembers, ProtocolJsonValue), OperationFailure>;

/// Publishes one prepared operation that loads no source state: its members, or its refusal.
pub(super) fn publish_outcome(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    route: DispatchRoute,
    outcome: PreparedOutcome,
) -> Result<i32, ProcessFailure> {
    match outcome {
        Ok((members, provenance)) => {
            publish_success(request, request_sha256, plan, members, provenance)
        }
        Err(failure) => publish_failure(request, request_sha256, plan, route, failure),
    }
}

/// Publishes one prepared state-consuming operation; its refusal carries the source state
/// configuration the verb admitted before it failed.
pub(super) fn publish_state_outcome(
    verb: StateVerb<'_>,
    route: DispatchRoute,
    outcome: PreparedOutcome,
) -> Result<i32, ProcessFailure> {
    let VerbContext {
        request,
        request_sha256,
        plan,
        ..
    } = verb.context;
    match outcome {
        Ok((members, provenance)) => {
            publish_success(request, request_sha256, plan, members, provenance)
        }
        Err(failure) => publish_state_failure(
            request,
            request_sha256,
            plan,
            route,
            verb.admitted_source_configuration,
            failure,
        ),
    }
}

/// Publishes every declared output from `members`, then the success report carrying `provenance`,
/// through the family's shared success publication with CubeCL's own route binding.
fn publish_success(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    members: PublishedMembers,
    provenance: ProtocolJsonValue,
) -> Result<i32, ProcessFailure> {
    let _receipt = kamerton_runner_support::publish_success_hashed_members(
        request,
        request_sha256,
        plan,
        members,
        provenance,
        ("rust_cubecl", |execution| {
            super::execution_resolution::resolve_execution(execution).is_ok()
        }),
    )
    .map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(SUCCESS_EXIT_CODE)
}

/// Publishes only the classified error report; no partial result artifact is ever committed.
fn publish_state_failure(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    route: DispatchRoute,
    source_configuration: Option<String>,
    mut failure: OperationFailure,
) -> Result<i32, ProcessFailure> {
    failure.source_configuration = source_configuration;
    publish_failure(request, request_sha256, plan, route, failure)
}

/// Publishes a classified graph error, optionally carrying authenticated state provenance.
pub(super) fn publish_failure(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    route: DispatchRoute,
    failure: OperationFailure,
) -> Result<i32, ProcessFailure> {
    if let Some(denial) = failure.denial {
        return capability_refusal::publish_with_source(
            request,
            request_sha256,
            plan,
            denial,
            failure.source_configuration.as_deref(),
        );
    }
    let phase = request.verb().replace('-', "_");
    let io_reason = format!("invalid_{phase}_artifact");
    let failed_reason = format!("{phase}_failed_after_admission");
    let (status, exit_code, reason, reached_route) = match failure.class {
        OperationFailureClass::Usage => (
            USAGE_OR_CONFIGURATION_ERROR_STATUS,
            USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE,
            "invalid_request_or_configuration",
            None,
        ),
        OperationFailureClass::Io => (
            IO_OR_FORMAT_ERROR_STATUS,
            IO_OR_FORMAT_ERROR_EXIT_CODE,
            io_reason.as_str(),
            None,
        ),
        OperationFailureClass::NonFinite => {
            (NON_FINITE_STATUS, NON_FINITE_EXIT_CODE, "non_finite", None)
        }
        OperationFailureClass::Failed => (
            FAILED_STATUS,
            FAILED_EXIT_CODE,
            failed_reason.as_str(),
            None,
        ),
        OperationFailureClass::Unimplemented => (
            FAILED_STATUS,
            FAILED_EXIT_CODE,
            OPERATION_NOT_IMPLEMENTED_REASON_CODE,
            Some(route.route_id(super::dispatch::ROUTE_ENGINE_ID)),
        ),
    };
    let error = ProtocolError::new(reason, failure.message, reached_route)
        .map_err(|_| ProcessFailure::IoOrFormat)?;
    let report = outcome_report::error_report_with_provenance(
        request,
        request_sha256,
        outcome_report::ErrorOutcome {
            status,
            exit_code,
            error,
            inputs: request.inputs().into(),
        },
        outcome_report::failure_provenance(failure.source_configuration.as_deref()),
    );
    let _receipt =
        publish_artifacts(plan, &report, Vec::new()).map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(exit_code)
}

/// Binds exact output bytes to the request's declared role, contract, media type and path.
pub(super) fn declared_output(
    request: &EngineRequest,
    role: &str,
    bytes: &[u8],
) -> Result<ArtifactReference, OperationFailure> {
    kamerton_runner_support::declared_member_reference(request.expected_outputs(), role, bytes)
        .ok_or_else(|| OperationFailure::failed("output declaration absent"))
}

/// Binds already-hashed immutable output bytes to the request's declared role metadata.
pub(super) fn declared_output_with_sha256(
    request: &EngineRequest,
    role: &str,
    byte_count: usize,
    sha256: &str,
) -> Result<ArtifactReference, OperationFailure> {
    kamerton_runner_support::declared_member_reference_with_sha256(
        request.expected_outputs(),
        role,
        byte_count,
        sha256,
    )
    .ok_or_else(|| OperationFailure::failed("output declaration absent"))
}
