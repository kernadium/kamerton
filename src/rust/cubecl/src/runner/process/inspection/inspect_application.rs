//! Ordinary read-only inspect over authenticated evidence, with report-last publication.
use super::snapshot_producer::SourceContext;
use super::{
    apply_inputs, artifact_authentication::AuthenticatedInputs, cache_authority, inspect_cache,
    inspect_request, inspection_json, operation_failure::OperationFailure, outcome_report,
    verb_publication::PreparedOutcome,
};
use crate::engine::CubeClRuntimeRoute;
use crate::runner::diagnostic_snapshot::OrdinaryEngineSnapshot;
use kamerton_contracts::v1::EngineRequest;
use kamerton_diagnostics::{
    DiagnosticInspectionRequest, ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
};
use kamerton_runner_support::PublishedMember;

/// Prepares one admitted inspect: its diagnostic snapshot under the empty report provenance.
pub(super) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    runtime_route: CubeClRuntimeRoute,
    source: Option<&SourceContext>,
) -> PreparedOutcome {
    let admitted = inspect_request::admit(request).map_err(OperationFailure::usage)?;
    if let Some(group) = admitted.unserved_group {
        return Err(OperationFailure::unimplemented(format!(
            "inspect {group} evidence is not served yet"
        )));
    }
    let parameters = apply_inputs::authenticated_input(request, authenticated, "parameters")?;
    let mut snapshot =
        OrdinaryEngineSnapshot::capture(&admitted.configuration, parameters.artifact())
            .map_err(capture_failure)?;
    if request
        .inputs()
        .iter()
        .any(|input| input.name() == "gradient_snapshot")
    {
        let evidence =
            apply_inputs::admit_gradient_evidence(request, authenticated, &admitted.configuration)?;
        let gradients =
            apply_inputs::authenticated_input(request, authenticated, "gradient_snapshot")?;
        snapshot
            .adopt_gradients(
                &admitted.configuration,
                gradients.artifact(),
                &evidence.parameter_generation_id,
                &evidence.parameter_fingerprint_sha256,
            )
            .map_err(capture_failure)?;
    }
    if request
        .inputs()
        .iter()
        .any(|input| input.name() == "activation_cache")
    {
        adopt_cache(
            request,
            authenticated,
            &admitted.configuration,
            &mut snapshot,
            (runtime_route, source),
        )?;
    }
    super::inspect_capture::adopt(
        request,
        authenticated,
        &admitted.configuration,
        &mut snapshot,
    )?;
    let optimizer = super::inspect_optimizer::capture(
        request,
        authenticated,
        &admitted.configuration,
        &snapshot,
    )?;
    let inspection = kamerton_diagnostics::inspect(DiagnosticInspectionRequest::new(
        &admitted.configuration,
        &snapshot,
        optimizer
            .as_ref()
            .map(|value| -> &dyn ReadOnlyDiagnosticOptimizerSnapshot { value }),
    ))
    .map_err(diagnostic_failure)?;
    let diagnostic_snapshot = inspection_json::project(
        &inspection,
        snapshot.parameter_generation_id(),
        request.inputs(),
        admitted.configuration.model_configuration().block_count() as u64,
    )?;
    let member = PublishedMember::new("diagnostic_snapshot", diagnostic_snapshot);
    Ok((vec![member], outcome_report::empty_provenance()))
}

fn diagnostic_failure(error: kamerton_diagnostics::DiagnosticError) -> OperationFailure {
    if error == kamerton_diagnostics::DiagnosticError::InternalContract("non-finite formula result")
    {
        OperationFailure::classified(
            super::operation_failure::OperationFailureClass::NonFinite,
            error,
        )
    } else {
        OperationFailure::failed(error)
    }
}

fn adopt_cache(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &kamerton_configuration::AdmittedConfiguration,
    snapshot: &mut OrdinaryEngineSnapshot,
    (runtime, source): (CubeClRuntimeRoute, Option<&SourceContext>),
) -> Result<(), OperationFailure> {
    let cache = apply_inputs::authenticated_input(request, authenticated, "activation_cache")?;
    let report =
        apply_inputs::authenticated_input(request, authenticated, "activation_cache_report")?;
    let producer = super::snapshot_producer::actual(source, runtime)?;
    let evidence = cache_authority::admit(request, configuration, report.bytes, cache, &producer)?;
    let signals = inspect_cache::capture(
        configuration,
        cache,
        &evidence.parameter_generation_id,
        &evidence.input.sha256,
    )?;
    snapshot
        .adopt_graph(
            signals,
            cache.reference.sha256(),
            &evidence.parameter_generation_id,
            &evidence.parameter_fingerprint_sha256,
        )
        .map_err(capture_failure)
}

pub(super) fn capture_failure(
    error: crate::runner::diagnostic_snapshot::CubeClDiagnosticCaptureError,
) -> OperationFailure {
    match error {
        crate::runner::diagnostic_snapshot::CubeClDiagnosticCaptureError::EngineState(error) => error.into(),
        crate::runner::diagnostic_snapshot::CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch => {
            OperationFailure::usage(error)
        }
        error => OperationFailure::failed(error),
    }
}
