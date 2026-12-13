//! Closed provider-result representation with the caller's explicit semantic-law authority.

use super::{
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY, OPTIMIZER_RESET_MATERIAL_PROVIDER_IDENTITY,
    OPTIMIZER_RESET_MATERIAL_ROUTE_IDENTITY, OptimizerResetMaterialRequest,
    OptimizerResetRepresentationError, OptimizerResetSliceMaterial,
};

/// Complete provider response with an exact echoed request and closed identities.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerResetMaterialResult {
    request: OptimizerResetMaterialRequest,
    provider_identity: String,
    seed_identity: String,
    route_identity: String,
    initialization_lineage_identity_sha256: String,
    slices: Vec<OptimizerResetSliceMaterial>,
}

impl OptimizerResetMaterialResult {
    /// Captures one complete provider response before engine-owned authentication.
    #[must_use]
    pub fn new(
        request: OptimizerResetMaterialRequest,
        provider_identity: String,
        seed_identity: String,
        route_identity: String,
        initialization_lineage_identity_sha256: String,
        slices: Vec<OptimizerResetSliceMaterial>,
    ) -> Self {
        Self {
            request,
            provider_identity,
            seed_identity,
            route_identity,
            initialization_lineage_identity_sha256,
            slices,
        }
    }
}

/// Authenticates complete request/result equality against the frozen reset material contract.
///
/// # Errors
///
/// Refuses a request authority, provider identity, lineage, route, seed or slice-count mismatch.
pub fn authenticate_optimizer_reset_material_result(
    request: &OptimizerResetMaterialRequest,
    result: OptimizerResetMaterialResult,
    neuron_reset_prng_id: &str,
) -> Result<Vec<OptimizerResetSliceMaterial>, OptimizerResetRepresentationError> {
    if !(valid_request(request, neuron_reset_prng_id) && valid_result(request, &result)) {
        return Err(OptimizerResetRepresentationError::InvalidMaterial(
            "provider binding",
        ));
    }
    Ok(result.slices)
}

fn valid_request(request: &OptimizerResetMaterialRequest, neuron_reset_prng_id: &str) -> bool {
    request.configuration_identity() == OPTIMIZER_RESET_CONFIGURATION_IDENTITY
        && !request.parameter_seed_identity().is_empty()
        && request.neuron_reset_prng_id() == neuron_reset_prng_id
        && !request.selections().is_empty()
}

fn valid_result(
    request: &OptimizerResetMaterialRequest,
    result: &OptimizerResetMaterialResult,
) -> bool {
    result.request == *request
        && result.provider_identity == OPTIMIZER_RESET_MATERIAL_PROVIDER_IDENTITY
        && result.seed_identity == request.parameter_seed_identity()
        && result.route_identity == OPTIMIZER_RESET_MATERIAL_ROUTE_IDENTITY
        && result.initialization_lineage_identity_sha256
            == request.initialization_lineage_identity_sha256()
        && result.slices.len() == request.selections().len()
}
