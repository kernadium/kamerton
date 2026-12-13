//! Ordinary private forward/backward from authenticated bare or producer-bound parameters.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use super::super::publication::verb_publication::{PreparedOutcome, ReportProvenance};
use super::super::snapshot::snapshot_producer::SourceContext;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest};

/// Prepares an ordinary backward; the dispatching runner publishes it.
pub(in crate::runner) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    source: Option<&SourceContext>,
) -> PreparedOutcome {
    prepare_members(
        request,
        authenticated,
        super::super::snapshot::snapshot_producer::ProducerEvidence::Required(source),
    )
}

pub(in crate::runner) fn prepare_members(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    evidence: super::super::snapshot::snapshot_producer::ProducerEvidence<'_>,
) -> PreparedOutcome {
    let admission = super::backward_request::admit(request).map_err(OperationFailure::usage)?;
    if admission.unactivated_variant {
        return Err(OperationFailure::unimplemented(
            "backward diagnostic variant is not activated",
        ));
    }
    let configuration = &admission.configuration;
    let mut owner = super::super::parameter_state::capture(request, authenticated, configuration)?;
    let input =
        super::super::forward::forward_tensors::input(request, authenticated, configuration)?;
    let target =
        super::super::forward::forward_tensors::target(request, authenticated, configuration)?;
    let producer = evidence.resolve()?;
    let gradients = super::super::evaluate_optimizer_gradients(
        &mut owner,
        configuration,
        &input.view().map_err(OperationFailure::usage)?,
        &target.view()?,
    )?;
    let backward_output = super::backward_artifacts::backward_output(gradients.result())?;
    let gradient_snapshot = super::backward_artifacts::gradient_snapshot(gradients.result())?;
    let artifact = output_artifact(request, "gradient_snapshot", &gradient_snapshot)?;
    let snapshots = if let Some(producer) = producer {
        vec![super::super::snapshot::gradient_snapshot::project(
            request,
            configuration,
            super::super::snapshot::gradient_snapshot::GradientSnapshotBinding {
                generation: gradients
                    .result()
                    .gradient_registry()
                    .source_parameter_generation_id(),
                fingerprint: owner.parameter_registry().parameter_fingerprint_sha256(),
                payload: &gradient_snapshot,
                artifact: &artifact,
            },
            producer,
        )?]
    } else {
        Vec::new()
    };

    let provenance = ReportProvenance {
        snapshots,
        ..ReportProvenance::default()
    };
    Ok((
        vec![
            ("backward_output", backward_output),
            ("gradient_snapshot", gradient_snapshot),
        ],
        provenance.into_json(),
    ))
}

pub(in crate::runner) fn output_artifact(
    request: &EngineRequest,
    role: &str,
    bytes: &[u8],
) -> Result<ArtifactReference, OperationFailure> {
    kamerton_runner_support::declared_member_reference(request.expected_outputs(), role, bytes)
        .ok_or_else(|| OperationFailure::failed("output declaration absent"))
}
