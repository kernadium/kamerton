//! Ordinary cached backward and immutable dump over authenticated producer-owned stores.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use super::super::publication::verb_publication::{PreparedOutcome, ReportProvenance};
use super::super::snapshot::snapshot_producer::SourceContext;
use super::super::training::training_state::{bytes, reference};
use crate::engine;
use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};

/// Prepares a cached backward or an activation dump; the dispatching runner publishes it.
pub(in crate::runner) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    profile: EducationalExecutionProfile,
    source: Option<&SourceContext>,
) -> PreparedOutcome {
    let dumping = request.verb() == "dump-activations";
    let configuration = if dumping {
        dump_admission(request)?
    } else {
        let admission = super::backward_request::admit(request).map_err(OperationFailure::usage)?;
        if admission.unactivated_variant {
            return Err(OperationFailure::unimplemented(
                "cached backward diagnostic variant is not activated",
            ));
        }
        admission.configuration
    };
    let producer = super::super::snapshot::snapshot_producer::actual(source)?;
    let payload = bytes(authenticated, "activation_cache")?;
    let authority = super::cache_snapshot::admit(
        request,
        &configuration,
        bytes(authenticated, "activation_cache_report")?,
        payload,
        producer.clone(),
    )?;
    if dumping {
        let provenance = ReportProvenance {
            snapshots: vec![authority.snapshot],
            ..ReportProvenance::default()
        };
        return Ok((
            vec![("activation_cache", payload.to_vec())],
            provenance.into_json(),
        ));
    }
    let mut owner = super::super::parameter_state::capture(request, authenticated, &configuration)?;
    super::super::parameter_state::adopt(
        &mut owner,
        &configuration,
        bytes(authenticated, "parameters")?,
        reference(request, "parameters")?,
        &authority.generation,
        &authority.fingerprint,
    )?;
    let target =
        super::super::forward::forward_tensors::target(request, authenticated, &configuration)?;
    let target = target.view()?;
    engine::validate_graph_target(
        owner.model_configuration(),
        *configuration
            .workload_configuration()
            .ok_or_else(|| OperationFailure::usage("workload absent"))?,
        &target,
    )
    .map_err(engine::GraphExecutionError::from)?;
    let restored = engine::restore_activation_cache(
        &mut owner,
        &configuration,
        payload,
        reference(request, "activation_cache")?.sha256(),
        authority.input.sha256(),
        profile,
    )
    .map_err(super::super::forward::cache_forward::cache_failure)?;
    let backward = engine::backward(&mut owner, &restored, &target, authority.input.sha256())
        .map_err(|error| execution_failure(error, owner.activation_cache().is_none()))?;
    project_backward(request, &configuration, &authority, &backward, producer)
}

fn project_backward(
    request: &EngineRequest,
    configuration: &crate::configuration::AdmittedConfiguration,
    authority: &super::cache_snapshot::CacheAuthority,
    backward: &engine::GraphBackwardResult,
    producer: ProtocolJsonValue,
) -> PreparedOutcome {
    let output = super::backward_artifacts::backward_output(backward)?;
    let gradients = super::backward_artifacts::gradient_snapshot(backward)?;
    let artifact =
        super::backward_application::output_artifact(request, "gradient_snapshot", &gradients)?;
    let snapshot = super::super::snapshot::gradient_snapshot::project_graph(
        request,
        (configuration, configuration.configuration_sha256()),
        super::super::snapshot::gradient_snapshot::GradientSnapshotBinding {
            generation: &authority.generation,
            fingerprint: &authority.fingerprint,
            payload: &gradients,
            artifact: &artifact,
        },
        producer,
        false,
        &authority.input,
        Some(reference(request, "target")?),
    )?;
    let provenance = ReportProvenance {
        snapshots: vec![snapshot],
        ..ReportProvenance::default()
    };
    Ok((
        vec![
            ("backward_output", output),
            ("gradient_snapshot", gradients),
        ],
        provenance.into_json(),
    ))
}

fn execution_failure(error: engine::GraphExecutionError, consumed: bool) -> OperationFailure {
    let mut failure = OperationFailure::from(error);
    failure.message = format!(
        "{}; this invocation's restored cache authority {}",
        failure.message,
        if consumed {
            "was consumed by numerical backward execution"
        } else {
            "remains unconsumed after prevalidation"
        }
    );
    failure
}

fn dump_admission(
    request: &EngineRequest,
) -> Result<crate::configuration::AdmittedConfiguration, OperationFailure> {
    kamerton_host_runner::request_roles::backward_request::admit_dump_activations(request)
        .map_err(OperationFailure::usage)
}
