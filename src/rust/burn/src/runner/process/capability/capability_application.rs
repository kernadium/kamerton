//! Actual capability query and report-last publication; host controls never bind a device.

use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};
use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation};

pub(super) fn execute(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    invocation: &RunnerInvocation,
) -> Result<u8, u8> {
    if !admitted(request) {
        return super::outcome::failure(
            request,
            digest,
            plan,
            true,
            "capabilities requires empty configuration/inputs and one evidence output",
        );
    }
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    {
        let mut observation = match crate::engine::query_capability_evidence_for_backend(
            request.requested_execution().backend_id(),
        ) {
            Ok(value) => value,
            Err(error) if error == "HIP target identity was not observed" => {
                return refusal(request, digest, plan, &error);
            }
            Err(error) => {
                return super::outcome::reached_failure(request, digest, plan, 1, &error);
            }
        };
        let resident = match observe_resident() {
            Ok(value) => value,
            Err((code, reason)) => {
                return super::outcome::reached_failure(request, digest, plan, code, &reason);
            }
        };
        observation.resident_forward_sequence = Some(resident);
        let producer = kamerton_runner_support::producer_identity().map_err(|_| 4_u8)?;
        let argv = invocation
            .producer_argv("kamerton-engine-rust_burn")
            .map_err(|_| 4_u8)?;
        let product = super::capability_product::prepare(&observation, request, &argv, &producer)
            .map_err(|_| 4_u8)?;
        super::capability_product::verify(&product, &observation, request, &argv, &producer)
            .map_err(|_| 4_u8)?;
        super::outcome::capability_success(request, digest, plan, product)
    }
    #[cfg(not(any(feature = "cpu", feature = "rocm")))]
    {
        let _ = invocation;
        super::outcome::failure(
            request,
            digest,
            plan,
            false,
            "this executable has no ROCm capability implementation",
        )
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn observe_resident() -> Result<
    kamerton_contracts::v1::TrainingStateResidencyInventory,
    super::parameter_authority::Failure,
> {
    super::resident_observation::observe().map_err(|error| {
        let code = if super::outcome::has_nonfinite_cause(error.as_ref()) {
            3
        } else {
            1
        };
        (code, error.to_string())
    })
}

fn admitted(request: &EngineRequest) -> bool {
    request
        .configuration()
        .object_members()
        .is_some_and(<[_]>::is_empty)
        && request.inputs().is_empty()
        && request.expected_outputs().len() == 1
        && request.expected_outputs()[0].name() == "capability_evidence"
        && request.expected_outputs()[0].contract_id() == ENGINE_PROTOCOL_CONTRACT_ID
        && request.expected_outputs()[0].media_type() == "application/json"
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn refusal(
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    error: &str,
) -> Result<u8, u8> {
    use kamerton_contracts::v1::CapabilityRefusal;
    let registry = super::capability_registry::registry_for_backend(
        request.requested_execution().backend_id(),
    )
    .map_err(|_| 4_u8)?;
    let id = format!(
        "{}.{}",
        super::capability_registry::route(request.requested_execution().backend_id())
            .map_err(|_| 4_u8)?,
        super::capability_registry::TARGET
    );
    let registration = registry.require(&id).map_err(|_| 4_u8)?;
    let refusal = CapabilityRefusal::new(
        registration.unsupported_reason_code(),
        error,
        id,
        false,
        &registry,
    )
    .map_err(|_| 4_u8)?;
    super::outcome::capability_refusal(request, digest, plan, refusal)
}

#[cfg(test)]
#[path = "capability_application/when_capability_envelopes_are_admitted.rs"]
mod when_capability_envelopes_are_admitted;
