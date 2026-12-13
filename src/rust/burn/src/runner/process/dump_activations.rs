//! Validates and republishes immutable producer cache bytes without numerical execution.

use super::{admission, initialization, outcome};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation, authenticate_inputs};
#[cfg(test)]
mod when_immutable_cache_dump_is_admitted_tests;

pub(super) fn execute(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    let configuration = outcome::admitted_configuration(request, digest, plan, admit(request))?;
    let authenticated = authenticate_inputs(
        invocation.request_path(),
        request,
        &["activation_cache", "activation_cache_report"],
    )
    .map_err(|_| 4_u8)?;
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    {
        match prepare(invocation, request, &authenticated, &configuration) {
            Ok((products, provenance)) => {
                outcome::success_with_provenance(request, digest, plan, products, provenance)
            }
            Err((code, reason)) => outcome::reached_failure(request, digest, plan, code, &reason),
        }
    }
    #[cfg(not(any(feature = "cpu", feature = "rocm")))]
    {
        let _ = (configuration, authenticated);
        outcome::unavailable_runtime(request, digest, plan)
    }
}

fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = initialization::configuration(request)?;
    if configuration.workload_configuration().is_some() {
        return Err("dump-activations requires null workload_configuration");
    }
    let roles = [
        ("activation_cache", admission::TENSORPACK),
        ("activation_cache_report", admission::PROTOCOL),
    ];
    if request.inputs().len() != roles.len()
        || !roles.iter().all(|(name, identity)| {
            request.inputs().iter().any(|input| {
                input.name() == *name && (input.contract_id(), input.media_type()) == *identity
            })
        })
    {
        return Err("dump-activations input inventory differs");
    }
    admission::admit_exact_outputs(
        request,
        &[("activation_cache", admission::TENSORPACK)],
        "dump-activations output inventory differs",
    )?;
    Ok(configuration)
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    authenticated: &kamerton_runner_support::AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<super::PublishedPhase, super::parameter_authority::Failure> {
    let producer = super::snapshot::producer(
        invocation.source_context(),
        request.requested_execution().backend_id(),
    )?;
    let evidence = super::cache_authority::admit(request, authenticated, configuration, producer)?;
    crate::engine::validate_activation_cache_records(
        configuration.model_configuration(),
        &evidence.configuration_sha256,
        &evidence.generation,
        configuration.execution_configuration(),
        super::cache_authority::records(request, authenticated)?,
    )
    .map_err(super::backward_from_cache::native::cache_failure)?;
    let payload = super::cache_authority::bytes(authenticated, "activation_cache")?.to_vec();
    Ok((
        vec![kamerton_runner_support::PublishedMember::new(
            "activation_cache",
            payload,
        )],
        super::snapshot::provenance([evidence.record]),
    ))
}
