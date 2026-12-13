//! Joins observation, complete build-owned roster and exact evidence before publication.

use crate::engine::capability_observation::BurnExecutedCapabilityObservation;
use kamerton_contracts::v1::{
    ArtifactReference, CapabilitiesResult, CapabilityDeviceKey, EngineRequest, TargetIdentity,
};
use kamerton_cryptography::sha256_hex;

pub(super) struct Product {
    pub(super) evidence: Vec<u8>,
    pub(super) reference: ArtifactReference,
    pub(super) result: CapabilitiesResult,
}

pub(super) fn prepare(
    observation: &BurnExecutedCapabilityObservation,
    request: &EngineRequest,
    argv: &[Box<str>],
    producer: &str,
) -> Result<Product, String> {
    crate::engine::capability_observation::validate(observation).map_err(str::to_owned)?;
    let execution = request.requested_execution();
    if !super::execution::offered(execution) || observation.backend_id != execution.backend_id() {
        return Err("Burn capability route differs".into());
    }
    let (target_scheme, target_value) = match observation.backend_id.as_str() {
        "burn_rocm" => ("hip_gcn_arch_name", observation.architecture.as_str()),
        "burn_flex" => ("rust_target_triple", env!("KAMERTON_RUST_TARGET_TRIPLE")),
        _ => return Err("foreign Burn capability backend".into()),
    };
    let device = CapabilityDeviceKey::new(
        execution.engine_id(),
        execution.backend_id(),
        execution.provider_id(),
        execution.device_id(),
        TargetIdentity::new(target_scheme, target_value).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let registry = super::capability_registry::registry_for_backend(&observation.backend_id)?;
    let roster = sha256_hex(&super::declared_selftest::build_owned_roster()?);
    let evidence =
        super::capability_evidence::serialize(observation, &device, producer, &registry)?;
    let output = request
        .expected_outputs()
        .first()
        .ok_or("capability output absent")?;
    let reference = ArtifactReference::new(
        output.name().into(),
        output.contract_id().into(),
        output.media_type().into(),
        output.path().into(),
        evidence.len().to_string().into(),
        sha256_hex(&evidence).into(),
    );
    let result = super::capability_result::compose(
        observation,
        device,
        &reference,
        super::capability_result::Producer {
            argv,
            sha256: producer,
        },
        &registry,
        &roster,
    )
    .map_err(|error| error.to_string())?;
    result
        .require_resident_forward_observation(
            &kamerton_contracts::v1::parse_json(&evidence).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
    Ok(Product {
        evidence,
        reference,
        result,
    })
}

/// Checks the complete private product against its actual observed and declared inputs.
pub(super) fn verify(
    product: &Product,
    observation: &BurnExecutedCapabilityObservation,
    request: &EngineRequest,
    argv: &[Box<str>],
    producer: &str,
) -> Result<(), String> {
    let expected = prepare(observation, request, argv, producer)?;
    if product.evidence != expected.evidence
        || product.reference != expected.reference
        || product.result != expected.result
    {
        return Err("Burn capability evidence, declaration or typed result differs".into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "capability_product/when_capability_products_are_joined.rs"]
mod when_capability_products_are_joined;
