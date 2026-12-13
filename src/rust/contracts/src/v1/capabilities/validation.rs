//! Complete capability-result cross-field validation.

use super::CapabilityAnswer;
use core::cmp::Ordering;

use super::model::{
    CapabilitiesResult, CapabilityDeviceKey, CapabilityDeviceRow, CapabilityEvidenceReference,
    CapabilityFactSlot, CapabilityPredicateRow,
};
use super::registry::{CapabilityPredicateRegistration, CapabilityRegistry};
use super::scalar_validation::{CapabilityContractError, dtype_index, require_sha256};
use crate::v1::ENGINE_PROTOCOL_CONTRACT_ID;

const DTYPE_PREDICATE_KINDS: [&str; 3] = [
    "type_present",
    "library_accelerated",
    "native_matrix_core_on_this_device",
];

pub(crate) fn compare_device_keys(
    left: &CapabilityDeviceKey,
    right: &CapabilityDeviceKey,
) -> Ordering {
    left.engine_id()
        .cmp(right.engine_id())
        .then_with(|| left.backend_id().cmp(right.backend_id()))
        .then_with(|| left.provider_id().cmp(right.provider_id()))
        .then_with(|| left.device_id().cmp(right.device_id()))
        .then_with(|| {
            left.target_identity()
                .scheme()
                .cmp(right.target_identity().scheme())
        })
        .then_with(|| {
            left.target_identity()
                .value()
                .cmp(right.target_identity().value())
        })
}

pub(crate) fn validate_result(
    result: &CapabilitiesResult,
    registry: &CapabilityRegistry,
) -> Result<(), CapabilityContractError> {
    if result.dtype_denominator_id() != ENGINE_PROTOCOL_CONTRACT_ID {
        return Err(error(
            "invalid_dtype_denominator_id",
            "dtype denominator identity must equal the engine protocol identity",
        ));
    }
    for pair in result.device_rows().windows(2) {
        if compare_device_keys(pair[0].device_key(), pair[1].device_key()) != Ordering::Less {
            return Err(error(
                "noncanonical_device_order",
                "device rows must have unique canonical keys in ascending order",
            ));
        }
    }
    for pair in result.predicate_rows().windows(2) {
        let order = compare_device_keys(pair[0].device_key(), pair[1].device_key())
            .then_with(|| pair[0].predicate_id().cmp(pair[1].predicate_id()));
        if order != Ordering::Less {
            return Err(error(
                "noncanonical_predicate_order",
                "predicate rows must have unique canonical keys in ascending order",
            ));
        }
    }
    for predicate in result.predicate_rows() {
        validate_predicate_row(predicate, result, registry)?;
    }
    for device in result.device_rows() {
        validate_device_row(device, result, registry)?;
    }
    Ok(())
}

fn validate_predicate_row(
    row: &CapabilityPredicateRow,
    result: &CapabilitiesResult,
    registry: &CapabilityRegistry,
) -> Result<(), CapabilityContractError> {
    if find_device(result, row.device_key()).is_none() {
        return Err(error(
            "predicate_device_missing",
            "every predicate row must resolve one exact device row",
        ));
    }
    let registration = registry.require(row.predicate_id())?;
    if registration.provider_route_id() != row.device_key().provider_route_id() {
        return Err(error(
            "predicate_provider_route_mismatch",
            "predicate registration and device provider route differ",
        ));
    }
    let Some(evidence) = row.evidence_reference() else {
        return validate_unclaimed_predicate(row, registration);
    };
    if row.predicate_value().proven_value().is_none() || row.missing_proof().is_some() {
        return Err(error(
            "invalid_proven_predicate",
            "proven answers require evidence and forbid missing_proof",
        ));
    }
    if registration.evaluation_classification() != evidence.provenance_class() {
        return Err(error(
            "predicate_evidence_class_mismatch",
            "predicate evidence class differs from its registration",
        ));
    }
    validate_evidence(evidence, row.device_key(), Some(row), result)?;
    if registration.predicate_kind() == "execution_environment_strict_scalar_semantics"
        && evidence.provenance_class() == "runtime_query"
    {
        require_sha256(evidence.query_id().unwrap_or_default())?;
    }
    Ok(())
}

fn validate_unclaimed_predicate(
    row: &CapabilityPredicateRow,
    registration: &CapabilityPredicateRegistration,
) -> Result<(), CapabilityContractError> {
    if row.predicate_value() == CapabilityAnswer::NotClaimed
        && registration.is_dtype_answer()
        && row
            .missing_proof()
            .is_some_and(|proof| !proof.trim().is_empty())
    {
        Ok(())
    } else {
        Err(error(
            "invalid_not_claimed_predicate",
            "unclaimed dtype answers require a missing-proof disclosure and no evidence",
        ))
    }
}

fn validate_device_row(
    device: &CapabilityDeviceRow,
    result: &CapabilitiesResult,
    registry: &CapabilityRegistry,
) -> Result<(), CapabilityContractError> {
    if device.dtype_capabilities().len() != 2
        || device
            .dtype_capabilities()
            .iter()
            .enumerate()
            .any(|(index, row)| dtype_index(row.dtype()) != Some(index))
    {
        return Err(error(
            "invalid_dtype_denominator",
            "dtype rows must be exactly bf16, fp32 in that order",
        ));
    }
    for registration in registry.registrations().iter().filter(|registration| {
        registration.provider_route_id() == device.device_key().provider_route_id()
    }) {
        let _ = require_predicate(result, device.device_key(), registration.predicate_id())?;
    }
    for dtype in device.dtype_capabilities() {
        for kind in DTYPE_PREDICATE_KINDS {
            let registration = registry.require_tuple(
                &device.device_key().provider_route_id(),
                Some(dtype.dtype()),
                kind,
            )?;
            let predicate =
                require_predicate(result, device.device_key(), registration.predicate_id())?;
            if predicate.predicate_value() != dtype.value_for_predicate_kind(kind)? {
                return Err(error(
                    "dtype_predicate_mismatch",
                    "dtype field differs from its exact same-device predicate row",
                ));
            }
        }
    }
    validate_instruction_routes(device)?;
    validate_fact_slot(device.topology().compute_unit_count(), device, result)?;
    validate_fact_slot(device.topology().wave_width(), device, result)?;
    validate_fact_slot(device.topology().shared_memory_size(), device, result)?;
    for level in [
        device.topology().cache_hierarchy().l1(),
        device.topology().cache_hierarchy().l2(),
        device.topology().cache_hierarchy().llc(),
    ] {
        validate_fact_slot(level.capacity(), device, result)?;
        validate_fact_slot(level.line_size(), device, result)?;
    }
    for route in device.instruction_routes() {
        validate_fact_slot(route.native_matrix_tile_shapes(), device, result)?;
    }
    Ok(())
}

fn validate_instruction_routes(
    device: &CapabilityDeviceRow,
) -> Result<(), CapabilityContractError> {
    for pair in device.instruction_routes().windows(2) {
        let order = dtype_index(pair[0].dtype())
            .cmp(&dtype_index(pair[1].dtype()))
            .then_with(|| {
                pair[0]
                    .instruction_mechanism()
                    .cmp(pair[1].instruction_mechanism())
            });
        if order != Ordering::Less {
            return Err(error(
                "noncanonical_instruction_order",
                "instruction routes must have unique canonical keys in ascending order",
            ));
        }
    }
    for dtype in device.dtype_capabilities() {
        validate_dtype_routes(dtype, device)?;
    }
    Ok(())
}

fn validate_dtype_routes(
    dtype: &super::model::DtypeCapabilityRow,
    device: &CapabilityDeviceRow,
) -> Result<(), CapabilityContractError> {
    let claimed_matrix = has_claimed_route(device, dtype.dtype(), "matrix");
    if claimed_matrix
        != (dtype.native_matrix_core_on_this_device() == CapabilityAnswer::Proven(true))
    {
        return Err(error(
            "native_matrix_route_mismatch",
            "native matrix capability differs from claimed matrix route existence",
        ));
    }
    if has_claimed_route(device, dtype.dtype(), "vector")
        && device.topology().wave_width().slot_state() != "reported"
    {
        return Err(error(
            "vector_route_without_wave_width",
            "claimed vector route requires a reported wave width",
        ));
    }
    Ok(())
}

fn has_claimed_route(device: &CapabilityDeviceRow, dtype: &str, kind: &str) -> bool {
    device
        .instruction_routes()
        .iter()
        .any(|route| route.dtype() == dtype && route.mechanism_kind() == kind && route.claimed())
}

fn validate_fact_slot<T>(
    slot: &CapabilityFactSlot<T>,
    device: &CapabilityDeviceRow,
    result: &CapabilitiesResult,
) -> Result<(), CapabilityContractError> {
    if let Some(reference) = slot.route_predicate() {
        let predicate = require_predicate(result, device.device_key(), reference.predicate_id())?;
        if predicate.predicate_value() != CapabilityAnswer::Proven(false)
            || reference.predicate_value()
        {
            return Err(error(
                "not_applicable_predicate_true",
                "not-applicable route predicate must resolve same-device false",
            ));
        }
    }
    if let Some(evidence) = slot.provenance().or(slot.non_exposure_evidence()) {
        validate_evidence(evidence, device.device_key(), None, result)?;
    }
    Ok(())
}

fn validate_evidence(
    evidence: &CapabilityEvidenceReference,
    device_key: &CapabilityDeviceKey,
    expected_predicate: Option<&CapabilityPredicateRow>,
    result: &CapabilitiesResult,
) -> Result<(), CapabilityContractError> {
    match evidence.provenance_class() {
        "runtime_query" if evidence.executed_device_identity() != Some(device_key) => Err(error(
            "runtime_evidence_device_mismatch",
            "runtime evidence must bind the exact executed device key",
        )),
        "compile_target" => {
            if evidence.target_identity() != Some(device_key.target_identity()) {
                return Err(error(
                    "compile_evidence_target_mismatch",
                    "compile-target evidence must bind the exact target identity",
                ));
            }
            let reference = evidence.capability_predicate().ok_or_else(|| {
                error(
                    "compile_evidence_predicate_missing",
                    "compile-target evidence is missing its predicate reference",
                )
            })?;
            let resolved = require_predicate(result, device_key, reference.predicate_id())?;
            if resolved.predicate_value() != CapabilityAnswer::Proven(reference.predicate_value())
                || expected_predicate.is_some_and(|expected| {
                    expected.predicate_id() != resolved.predicate_id()
                        || expected.device_key() != resolved.device_key()
                })
            {
                return Err(error(
                    "compile_evidence_predicate_mismatch",
                    "compile-target evidence predicate does not resolve its exact row",
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn find_device<'a>(
    result: &'a CapabilitiesResult,
    key: &CapabilityDeviceKey,
) -> Option<&'a CapabilityDeviceRow> {
    result
        .device_rows()
        .iter()
        .find(|row| row.device_key() == key)
}

fn require_predicate<'a>(
    result: &'a CapabilitiesResult,
    key: &CapabilityDeviceKey,
    predicate_id: &str,
) -> Result<&'a CapabilityPredicateRow, CapabilityContractError> {
    result
        .predicate_rows()
        .iter()
        .find(|row| row.device_key() == key && row.predicate_id() == predicate_id)
        .ok_or_else(|| {
            error(
                "required_predicate_missing",
                "required same-device predicate row is missing",
            )
        })
}

pub(crate) fn registration_reason_matches(
    registration: &CapabilityPredicateRegistration,
    reason_code: &str,
) -> Result<(), CapabilityContractError> {
    if registration.unsupported_reason_code() != reason_code {
        return Err(error(
            "unsupported_reason_mismatch",
            "false reason differs from the predicate registration",
        ));
    }
    Ok(())
}

fn error(code: &'static str, message: &'static str) -> CapabilityContractError {
    CapabilityContractError::new(code, message)
}
