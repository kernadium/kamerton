//! Optional ordinary-forward retention over the native cache owner and shared publication boundary.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use super::super::publication::verb_publication::{PreparedOutcome, ReportProvenance};
use super::super::snapshot::snapshot_producer::SourceContext;
use crate::engine;
use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::EngineRequest;

/// Prepares a forward that also retains its activation cache; the forward verb publishes it.
pub(in crate::runner) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    profile: EducationalExecutionProfile,
    source: Option<&SourceContext>,
) -> PreparedOutcome {
    prepare_members(
        request,
        authenticated,
        profile,
        super::super::snapshot::snapshot_producer::ProducerEvidence::Required(source),
    )
}

pub(in crate::runner) fn prepare_members(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    profile: EducationalExecutionProfile,
    evidence: super::super::snapshot::snapshot_producer::ProducerEvidence<'_>,
) -> PreparedOutcome {
    let admission = super::forward_request::admit(request).map_err(OperationFailure::usage)?;
    let configuration = &admission.configuration;
    let mut owner = super::super::parameter_state::capture(request, authenticated, configuration)?;
    let input = super::forward_tensors::input(request, authenticated, configuration)?;
    let target = admission
        .has_loss
        .then(|| super::forward_tensors::target(request, authenticated, configuration))
        .transpose()?;
    let producer = evidence.resolve()?;
    let batch = super::super::training::training_state::reference(request, "input")?.sha256();
    let result = engine::forward(
        &mut owner,
        *configuration
            .workload_configuration()
            .ok_or_else(|| OperationFailure::usage("workload absent"))?,
        &input.view().map_err(OperationFailure::usage)?,
        batch,
        profile,
    )?;
    let cache =
        engine::dump_activation_cache(&owner, &result, configuration).map_err(cache_failure)?;
    let artifact = super::super::backward::backward_application::output_artifact(
        request,
        "activation_cache",
        &cache,
    )?;
    let snapshots = if let Some(producer) = producer {
        vec![super::super::snapshot::gradient_snapshot::project_cache(
            request,
            configuration,
            super::super::snapshot::gradient_snapshot::GradientSnapshotBinding {
                generation: owner.parameter_generation_id(),
                fingerprint: owner.parameter_registry().parameter_fingerprint_sha256(),
                payload: &cache,
                artifact: &artifact,
            },
            producer,
        )?]
    } else {
        Vec::new()
    };

    let mut members = vec![
        ("output", super::forward_tensors::output(result.output()?)?),
        ("activation_cache", cache),
    ];
    if let Some(target) = target {
        members.push((
            "loss",
            super::forward_tensors::loss(&result.loss(&owner, &target.view()?)?)?,
        ));
    }
    let provenance = ReportProvenance {
        snapshots,
        ..ReportProvenance::default()
    };
    Ok((members, provenance.into_json()))
}

pub(in crate::runner) fn cache_failure(error: engine::CacheArtifactError) -> OperationFailure {
    match error {
        engine::CacheArtifactError::Format(message) => OperationFailure::io(message),
        engine::CacheArtifactError::IdentityMismatch => OperationFailure::usage(error),
        engine::CacheArtifactError::Operator(error) => {
            engine::GraphExecutionError::from(error).into()
        }
    }
}
