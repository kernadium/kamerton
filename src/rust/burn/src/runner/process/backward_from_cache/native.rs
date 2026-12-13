//! Authenticated native cache adoption, exact supplied target and report-last reverse publication.

use super::super::{cache_authority, graph, parameter_authority::Failure, snapshot};
use crate::engine::{
    ActivationCacheError, BurnParameterGenerationId, backward, capture_parameters,
    restore_activation_cache,
};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{AuthenticatedInputs, PublishedMember, RunnerInvocation};

pub(super) fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<super::super::PublishedPhase, Failure> {
    let producer = snapshot::producer(
        invocation.source_context(),
        request.requested_execution().backend_id(),
    )?;
    let evidence = cache_authority::admit(request, authenticated, configuration, producer.clone())?;
    let workload = configuration
        .workload_configuration()
        .ok_or_else(|| (2, "cache workload absent".into()))?;
    let target = graph::target(
        request,
        authenticated,
        workload.loss_identity(),
        "target",
        workload.batch_size() as u64,
        configuration.model_configuration().output_width() as u64,
    )?
    .ok_or_else(|| (2, "cache target absent".into()))?;
    super::super::ordinary_capability::require(configuration.execution_configuration())?;
    let generation = BurnParameterGenerationId::parse(&evidence.generation)
        .ok_or_else(|| (4, "cache generation malformed".into()))?;
    let parameters = graph::declared(request, "parameters")?;
    let (mut engine, fingerprint) = capture_parameters(
        configuration,
        cache_authority::bytes(authenticated, "parameters")?,
        parameters.sha256(),
        Some(generation),
    )
    .map_err(graph::state_failure)?;
    if fingerprint.as_str() != evidence.fingerprint {
        return Err((
            2,
            "explicit parameters do not match cache fingerprint".into(),
        ));
    }
    let (forward, batch) = restore_activation_cache(
        &mut engine,
        cache_authority::records(request, authenticated)?,
    )
    .map_err(cache_failure)?;
    let result = backward(&mut engine, &forward, &target.view(), &batch)
        .map_err(super::super::outcome::execution_failure)?;
    let output = super::super::backward::backward_output(&result)?;
    let gradients = super::super::backward::gradients(result.gradient_registry())?;
    let artifact = gradient_artifact(request, &gradients)?;
    let record = snapshot::project_gradient(
        request,
        configuration,
        snapshot::GradientBinding {
            identities: (&evidence.generation, &evidence.fingerprint),
            payload: &gradients,
            artifact: &artifact,
            input: &evidence.input,
            target: graph::declared(request, "target")?,
            verb: "backward-from-cache",
            producer,
        },
    )?;
    Ok((
        vec![
            PublishedMember::new("backward_output", output),
            PublishedMember::new("gradient_snapshot", gradients),
        ],
        snapshot::provenance([record]),
    ))
}

fn gradient_artifact(
    request: &EngineRequest,
    payload: &[u8],
) -> Result<kamerton_contracts::v1::ArtifactReference, Failure> {
    let output = request
        .expected_outputs()
        .iter()
        .find(|output| output.name() == "gradient_snapshot")
        .ok_or_else(|| (2, "cache gradient declaration absent".into()))?;
    Ok(kamerton_contracts::v1::ArtifactReference::new(
        output.name().into(),
        output.contract_id().into(),
        output.media_type().into(),
        output.path().into(),
        payload.len().to_string().into(),
        kamerton_cryptography::sha256_hex(payload).into(),
    ))
}

pub(in crate::process) fn cache_failure(reason: ActivationCacheError) -> Failure {
    let code = match reason {
        ActivationCacheError::NonFinite => 3,
        ActivationCacheError::Binding => 2,
        ActivationCacheError::Metadata | ActivationCacheError::Inventory => 4,
        ActivationCacheError::Authority | ActivationCacheError::Boundary(_) => 1,
    };
    (code, reason.to_string())
}
