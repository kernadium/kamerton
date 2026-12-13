//! Process adapter over the admitted Rust educational runner core.

use std::{ffi::OsString, io::Cursor};

use kamerton_contracts::v1::{
    EngineReport, EngineRequest, FAILED_EXIT_CODE, FAILED_STATUS,
    OPERATION_NOT_IMPLEMENTED_REASON_CODE, ProtocolError, SUCCESS_EXIT_CODE,
};

use super::{
    ArtifactPublicationPlan, ArtifactPublicationSource, DispatchRoute, DispatchSelection,
    RequestDispatchError, artifact_authentication,
    capability::{capability_evidence_verification, capability_result},
    initialization::initialization_application,
    protocol::{dispatch, execution_resolution},
    publish_artifacts,
};
use kamerton_runner_support::{
    AuthenticatedInputs, OrdinaryRequest, OrdinaryRoutes, ProcessFailure, RunnerInvocation,
};

/// Runs one exact shell-free educational-engine process invocation.
///
/// The returned value is the frozen protocol exit classification. No human-readable output is
/// written to stdout; success or reached-operation failure is committed through the report path.
///
/// `source` is the executable's build-owned source projection; tests without one pass `None`.
#[must_use]
pub fn run_process_with_source(
    arguments: impl IntoIterator<Item = OsString>,
    source: Option<kamerton_runner_support::SourceContext>,
) -> u8 {
    kamerton_runner_support::run_process_or_session(
        arguments,
        source,
        super::ordinary_session::run,
        |arguments, source| {
            kamerton_runner_support::ordinary_process_exit(
                arguments,
                source,
                OrdinaryRoutes {
                    validate_envelope: super::request_semantics::validate_envelope,
                    route_rules: dispatch::ROUTE_RULES,
                    consumed_roles: captured_roles,
                    input_capture_policy:
                        kamerton_host_runner::request_roles::forward_request::capture_policy,
                    preflight: check_forward_control,
                    execute: execute_selection,
                    refuse: publish_usage_report,
                },
            )
        },
    )
}

/// Authenticates and checks a forward sequence's control before any model or input file is read.
fn check_forward_control(
    ordinary: OrdinaryRequest<'_>,
    _selection: DispatchSelection,
) -> Option<Result<i32, ProcessFailure>> {
    let refusal = kamerton_host_runner::request_roles::forward_sequence::authenticate_control(
        ordinary.invocation.request_path(),
        ordinary.request,
    )
    .err()?;
    Some(super::publication::verb_publication::publish_failure(
        ordinary.request,
        ordinary.request_sha256,
        ordinary.plan,
        refusal,
    ))
}

fn execute_selection(
    ordinary: OrdinaryRequest<'_>,
    selection: DispatchSelection,
    authenticated: &AuthenticatedInputs,
) -> Result<i32, ProcessFailure> {
    let OrdinaryRequest {
        invocation,
        request,
        request_sha256,
        plan,
    } = ordinary;
    match selection.route() {
        DispatchRoute::Capabilities => {
            execute_capabilities(invocation, request, request_sha256, plan, selection)
        }
        DispatchRoute::Initialize => {
            initialization_application::execute(request, request_sha256, plan, authenticated)
        }
        DispatchRoute::Forward => super::forward::forward_application::execute(
            request,
            request_sha256,
            plan,
            authenticated,
            selection.resolved_execution(),
            invocation.source_context(),
        ),
        DispatchRoute::TrainStep => super::training::training_application::execute(
            request,
            request_sha256,
            plan,
            authenticated,
            invocation.source_context(),
        ),
        DispatchRoute::Backward
        | DispatchRoute::BackwardFromCache
        | DispatchRoute::DumpActivations => execute_retained(
            invocation,
            request,
            request_sha256,
            plan,
            authenticated,
            selection,
        ),
        DispatchRoute::ResetNeurons => {
            super::reset::reset_application::execute(request, request_sha256, plan, authenticated)
        }
        DispatchRoute::Train => super::training::train_application::execute(
            request,
            request_sha256,
            plan,
            authenticated,
        ),
        DispatchRoute::ApplyOptimizer => super::optimizer::apply_application::execute(
            request,
            request_sha256,
            plan,
            authenticated,
        ),
        _ => execute_auxiliary(request, request_sha256, plan, selection),
    }
}

fn execute_auxiliary(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    selection: DispatchSelection,
) -> Result<i32, ProcessFailure> {
    if selection.route() == DispatchRoute::Selftest {
        super::selftest::selftest_application::execute(request, request_sha256, plan)
    } else {
        publish_not_implemented(request, request_sha256, plan, selection)
    }
}

fn execute_retained(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    authenticated: &AuthenticatedInputs,
    selection: DispatchSelection,
) -> Result<i32, ProcessFailure> {
    let source = invocation.source_context();
    let outcome = if selection.route() == DispatchRoute::Backward {
        super::backward::backward_application::prepare(request, authenticated, source)
    } else {
        super::backward::cache_application::prepare(
            request,
            authenticated,
            selection.resolved_execution(),
            source,
        )
    };
    super::publication::verb_publication::publish_outcome(request, request_sha256, plan, outcome)
}

/// Returns the declared input roles whose authenticated bytes the selected route consumes.
pub(super) fn captured_roles(request: &EngineRequest, selection: DispatchSelection) -> Vec<&str> {
    match selection.route() {
        DispatchRoute::Initialize => vec!["initialization_input"],
        DispatchRoute::Forward
        | DispatchRoute::Backward
        | DispatchRoute::BackwardFromCache
        | DispatchRoute::DumpActivations
        | DispatchRoute::TrainStep
        | DispatchRoute::Train
        | DispatchRoute::ApplyOptimizer
        | DispatchRoute::ResetNeurons => {
            request.inputs().iter().map(|input| input.name()).collect()
        }
        _ => Vec::new(),
    }
}

fn execute_capabilities(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    selection: DispatchSelection,
) -> Result<i32, ProcessFailure> {
    let Some(roster_sha256) = capability_result::declared_selftest_roster_sha256()
        .map_err(|_| ProcessFailure::IoOrFormat)?
    else {
        return publish_not_implemented(request, request_sha256, plan, selection);
    };
    let producer_identity =
        artifact_authentication::producer_identity().map_err(|_| ProcessFailure::IoOrFormat)?;
    let producer_argv = invocation
        .producer_argv("kamerton-engine-rust_educational")
        .map_err(|_| ProcessFailure::IoOrFormat)?;
    let resident = match super::capability::resident_observation::observe() {
        Ok(resident) => resident,
        Err(failure) => {
            return super::publication::verb_publication::publish_failure(
                request,
                request_sha256,
                plan,
                failure,
            );
        }
    };
    let product = capability_result::construct(
        selection.resolved_execution(),
        request.requested_execution(),
        &request.expected_outputs()[0],
        capability_result::ProducerMetadata {
            argv: producer_argv.clone(),
            identity_sha256: &producer_identity,
            selftest_fixture_roster_sha256: &roster_sha256,
        },
        resident,
    )
    .map_err(|_| ProcessFailure::IoOrFormat)?;
    if !capability_evidence_verification::verify(
        &product.evidence_bytes,
        &product.evidence_reference,
        &product.result,
        &producer_identity,
        &producer_argv,
        &product.snapshot,
    ) {
        return Err(ProcessFailure::IoOrFormat);
    }
    let report = kamerton_runner_support::success_report(
        request,
        request_sha256,
        vec![product.evidence_reference].into_boxed_slice(),
        Some(product.result),
        super::publication::verb_publication::empty_provenance(),
    );
    let mut evidence = Cursor::new(product.evidence_bytes);
    let _receipt = publish_artifacts(
        plan,
        &report,
        vec![ArtifactPublicationSource::new(
            "capability_evidence",
            &mut evidence,
        )],
    )
    .map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(SUCCESS_EXIT_CODE)
}

fn publish_not_implemented(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    selection: DispatchSelection,
) -> Result<i32, ProcessFailure> {
    let error = ProtocolError::new(
        OPERATION_NOT_IMPLEMENTED_REASON_CODE,
        "The Rust educational engine has not implemented this protocol operation yet.",
        Some(selection.route().route_id(dispatch::ROUTE_ENGINE_ID)),
    )
    .map_err(|_| ProcessFailure::IoOrFormat)?;
    let report = outcome_report(
        request,
        request_sha256,
        FAILED_STATUS,
        FAILED_EXIT_CODE,
        error,
        request.inputs().into(),
        request.requested_execution().clone(),
    );
    let _receipt =
        publish_artifacts(plan, &report, Vec::new()).map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(FAILED_EXIT_CODE)
}

/// Publishes the usage report of a request the educational engine refused to dispatch.
pub(super) fn publish_usage_report(
    ordinary: OrdinaryRequest<'_>,
    error: RequestDispatchError,
) -> Result<i32, ProcessFailure> {
    // Only the recognized FP16 recipe refusal may name an admitted reporter.
    let resolved =
        match execution_resolution::resolve_execution(ordinary.request.requested_execution()) {
            Ok(_) => Some(ordinary.request.requested_execution().clone()),
            Err(_) if ordinary.request.requests_fp16() => {
                Some(execution_resolution::admitted_executions()[0].clone())
            }
            Err(_) => None,
        };
    kamerton_runner_support::publish_usage_refusal(
        ordinary,
        error.to_string(),
        resolved,
        (dispatch::ROUTE_ENGINE_ID, |execution| {
            execution_resolution::resolve_execution(execution).is_ok()
        }),
    )
}

fn outcome_report(
    request: &EngineRequest,
    request_sha256: &str,
    status: &str,
    code: i32,
    error: ProtocolError,
    inputs: Box<[kamerton_contracts::v1::ArtifactReference]>,
    resolved_execution: kamerton_contracts::v1::ExecutionConfiguration,
) -> EngineReport {
    kamerton_runner_support::non_result_error_report(
        request,
        request_sha256,
        kamerton_runner_support::NonResultErrorOutcome {
            status,
            exit_code: code,
            error,
            inputs,
            resolved_execution,
        },
        super::publication::verb_publication::empty_provenance(),
    )
}
