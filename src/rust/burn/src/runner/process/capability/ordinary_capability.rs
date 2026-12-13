//! One finite ordinary-route guard sharing the executed advertisement predicates.

use super::capability_registry;
use crate::engine::capability_observation::{BurnExecutedCapabilityObservation, ordinary_answer};
use kamerton_contracts::v1::CapabilityRefusal;

pub(super) const TARGET_ABSENT: &str = "HIP target identity was not observed";
const ORDINARY_ABSENT: &str = "Burn BF16 storage or fixed library projection witness refused";
const FP32_ABSENT: &str = "Burn Flex FP32 storage or library projection witness refused";
const BF16_STORAGE_ABSENT: &str = "Burn BF16 storage witness returned an evidenced negative";
const FP32_STORAGE_ABSENT: &str = "Burn Flex FP32 storage witness returned an evidenced negative";

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) fn require(
    configuration: &kamerton_configuration::ExecutionConfiguration,
) -> Result<(), super::parameter_authority::Failure> {
    require_backend(
        configuration.backend_id(),
        configuration.compute_data_type() == kamerton_configuration::NumericDataType::Float32,
    )
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) fn require_backend(
    backend: &str,
    fp32: bool,
) -> Result<(), super::parameter_authority::Failure> {
    let observation =
        crate::engine::query_capability_evidence_for_backend(backend).map_err(|error| {
            let code = if error == TARGET_ABSENT { 5 } else { 1 };
            (code, error)
        })?;
    evaluate_store(&observation, fp32)
}

#[cfg(test)]
fn evaluate(observation: &BurnExecutedCapabilityObservation) -> Result<(), (u8, String)> {
    evaluate_store(observation, false)
}

pub(super) fn evaluate_store(
    observation: &BurnExecutedCapabilityObservation,
    fp32: bool,
) -> Result<(), (u8, String)> {
    crate::engine::capability_observation::validate(observation)
        .map_err(|error| (1, error.to_owned()))?;
    let supported = ordinary_answer(observation, fp32);
    if supported == kamerton_contracts::v1::CapabilityAnswer::NotClaimed {
        return Err((
            1,
            "Burn required capability witness did not complete".into(),
        ));
    }
    let storage = &observation.storage[usize::from(fp32)];
    if !storage.passed() {
        return Err((
            5,
            if fp32 {
                FP32_STORAGE_ABSENT
            } else {
                BF16_STORAGE_ABSENT
            }
            .into(),
        ));
    }
    if supported == kamerton_contracts::v1::CapabilityAnswer::Proven(false) {
        return Err((5, if fp32 { FP32_ABSENT } else { ORDINARY_ABSENT }.into()));
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn refusal(message: &str) -> Result<CapabilityRefusal, String> {
    refusal_for_backend(message, "burn_rocm")
}

/// Only guard-owned exit-five explanations can become a same-backend capability refusal.
pub(super) fn refusal_for_backend(
    message: &str,
    backend: &str,
) -> Result<CapabilityRefusal, String> {
    let kind = match message {
        TARGET_ABSENT => capability_registry::TARGET,
        BF16_STORAGE_ABSENT => "bf16.type_present",
        ORDINARY_ABSENT => "bf16.library_accelerated",
        FP32_STORAGE_ABSENT if backend == "burn_flex" => "fp32.type_present",
        FP32_ABSENT if backend == "burn_flex" => "fp32.library_accelerated",
        _ => return Err("unknown Burn capability refusal".into()),
    };
    let registry = capability_registry::registry_for_backend(backend)?;
    let id = format!("{}.{kind}", capability_registry::route(backend)?);
    let registration = registry.require(&id).map_err(|error| error.to_string())?;
    CapabilityRefusal::new(
        registration.unsupported_reason_code(),
        message,
        id,
        false,
        &registry,
    )
    .map_err(|error| error.to_string())
}

#[cfg(test)]
#[path = "ordinary_capability/when_ordinary_bf16_capability_is_required.rs"]
mod when_ordinary_bf16_capability_is_required;
