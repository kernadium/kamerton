//! Admission of fresh MSE samples for an already-owned browser training session.

use kamerton_configuration::{AdmittedConfiguration, LossIdentity, admit_request_configuration};
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{
    AuthenticatedInputs,
    memory::{MemoryRefusal, memory_refusal, session_inputs, session_request},
};

/// Authenticates the two declared samples against the existing session before engine decoding.
///
/// # Errors
/// Rejects a changed configuration, an extra state/control role, or unverified sample bytes.
pub fn decode<T>(
    bytes: &[u8],
    resident: &AdmittedConfiguration,
    samples: impl FnOnce(&EngineRequest, &AuthenticatedInputs) -> Result<T, MemoryRefusal>,
) -> Result<T, MemoryRefusal> {
    session_request(bytes, |request, supplied| {
        let cfg = admit_request_configuration(request).map_err(|error| memory_refusal(2, error))?;
        let inputs = request.inputs();
        if request.verb() != "train-step"
            || request.allow_substitution()
            || cfg.configuration_sha256() != resident.configuration_sha256()
            || cfg.workload_configuration().and_then(|w| w.loss_identity())
                != Some(LossIdentity::MeanSquaredError)
            || !request.expected_outputs().is_empty()
            || inputs.len() != 2
            || !["input", "target"].iter().all(|name| {
                inputs.iter().any(|a| {
                    a.name() == *name
                        && a.contract_id() == kamerton_tensorpack::CONTRACT_ID
                        && a.media_type() == kamerton_tensorpack::MEDIA_TYPE
                })
            })
        {
            return Err(memory_refusal(
                2,
                "fresh batch requires the resident MSE configuration and only input and target",
            ));
        }
        samples(
            request,
            &session_inputs(request, supplied, &["input", "target"])?,
        )
    })
}
