//! Complete current configuration admission and exact request/execution agreement.

use core::fmt;

use crate::{AdmittedConfiguration, InitializationRecord};
use kamerton_contracts::v1::{
    EngineRequest, OptimizerResetMaterialAuthority, OptimizerResetMaterialRequest,
    canonicalize_protocol_json,
};
use kamerton_cryptography::sha256_hex;

/// Refusal while authenticating one optimizer reset-material request against training-state lineage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResetMaterialAuthorityError {
    /// Source initialization lineage digest could not be computed.
    InitializationIdentity,
    /// PRNG-001 reset identity lookup failed with a stable reason string.
    PrngIdentity(&'static str),
    /// Request authority fields disagree with the bound configuration, lineage, or generation.
    AuthorityMismatch,
}

impl fmt::Display for ResetMaterialAuthorityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InitializationIdentity => {
                formatter.write_str("initialization lineage identity is unavailable")
            }
            Self::PrngIdentity(reason) => formatter.write_str(reason),
            Self::AuthorityMismatch => formatter
                .write_str("reset material request authority disagrees with training state"),
        }
    }
}

impl std::error::Error for ResetMaterialAuthorityError {}

/// Authenticates one reset-material request against configuration, initialization lineage, and generation.
///
/// # Errors
/// Refuses unavailable initialization lineage, unavailable PRNG-001 identity, or any authority mismatch.
pub fn authenticate_reset_material_request(
    configuration: &AdmittedConfiguration,
    initialization: &InitializationRecord,
    generation: &str,
    request: &OptimizerResetMaterialRequest,
) -> Result<(), ResetMaterialAuthorityError> {
    let lineage = initialization
        .sha256()
        .map_err(|_| ResetMaterialAuthorityError::InitializationIdentity)?;
    let prng_id =
        crate::neuron_reset_prng_identity().map_err(ResetMaterialAuthorityError::PrngIdentity)?;
    if !request.matches_provider_authority(OptimizerResetMaterialAuthority {
        configuration_sha256: configuration.configuration_sha256(),
        current_parameter_generation_id: generation,
        parameter_seed: initialization.parameter_seed(),
        initialization_lineage_identity_sha256: &lineage,
        neuron_reset_prng_id: prng_id,
    }) {
        return Err(ResetMaterialAuthorityError::AuthorityMismatch);
    }
    Ok(())
}

/// Authenticates current configuration bytes and exact request/configuration execution agreement.
///
/// Engine route admission remains caller-owned; no substitution or provider is selected here.
///
/// # Errors
/// Refuses malformed configuration or any requested/configured execution mismatch.
pub fn admit_request_configuration(
    request: &EngineRequest,
) -> Result<AdmittedConfiguration, &'static str> {
    let bytes = canonicalize_protocol_json(request.configuration())
        .map_err(|_| "noncanonical configuration")?;
    let configuration =
        AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &sha256_hex(&bytes))
            .map_err(|_| "complete current configuration required")?;
    let members = request
        .configuration()
        .object_members()
        .ok_or("configuration must be an object")?;
    let execution = members
        .iter()
        .find(|(name, _)| name.as_ref() == "execution_configuration")
        .ok_or("execution configuration missing")?;
    let execution = kamerton_contracts::v1::request_schema::parse_execution(execution.1.clone())
        .map_err(|_| "invalid execution configuration")?;
    if &execution != request.requested_execution() {
        return Err("configuration and requested execution differ");
    }
    Ok(configuration)
}
