//! Burn-owned finite predicate identities for explicit CPU and GPU provider routes.

use kamerton_contracts::v1::{
    CapabilityContractError, CapabilityPredicateRegistration,
    CapabilityPredicateRegistrationValues, CapabilityRegistry,
};

pub(super) const ROUTE: &str = "rust_burn.burn_rocm.burn";
pub(super) const CPU_ROUTE: &str = "rust_burn.burn_flex.burn";
pub(super) const TARGET: &str = "target_identity_observed";
pub(super) const DTYPES: [&str; 2] = ["bf16", "fp32"];
pub(super) const KINDS: [&str; 3] = [
    "type_present",
    "library_accelerated",
    "native_matrix_core_on_this_device",
];

#[cfg(test)]
pub(super) fn registry() -> Result<CapabilityRegistry, CapabilityContractError> {
    for_route(ROUTE)
}

pub(super) fn route(backend: &str) -> Result<&'static str, String> {
    match backend {
        "burn_rocm" => Ok(ROUTE),
        "burn_flex" => Ok(CPU_ROUTE),
        _ => Err("foreign Burn capability backend".into()),
    }
}

pub(super) fn registry_for_backend(backend: &str) -> Result<CapabilityRegistry, String> {
    for_route(route(backend)?).map_err(|error| error.to_string())
}

fn for_route(route: &str) -> Result<CapabilityRegistry, CapabilityContractError> {
    let mut rows = Vec::new();
    for dtype in DTYPES {
        for kind in KINDS {
            rows.push(registration(route, Some(dtype), kind)?);
        }
    }
    rows.push(registration(route, None, TARGET)?);
    CapabilityRegistry::new(rows)
}

fn registration(
    route: &str,
    dtype: Option<&str>,
    kind: &str,
) -> Result<CapabilityPredicateRegistration, CapabilityContractError> {
    let suffix = match dtype {
        Some(dtype) => format!("{dtype}.{kind}"),
        None => kind.into(),
    };
    CapabilityPredicateRegistration::new(CapabilityPredicateRegistrationValues {
        provider_route_id: route.into(),
        dtype: dtype.map(Into::into),
        predicate_kind: kind.into(),
        predicate_id: format!("{route}.{suffix}").into(),
        evaluation_classification: classification(route, dtype, kind).into(),
        unsupported_reason_code: reason(route, kind).into(),
    })
}

fn classification(route: &str, dtype: Option<&str>, kind: &str) -> &'static str {
    match (dtype, kind) {
        (Some("bf16"), "type_present" | "library_accelerated") | (Some("fp32"), "type_present") => {
            "runtime_query"
        }
        (None, TARGET) if route == ROUTE => "runtime_query",
        (Some("fp32"), "library_accelerated") if route == CPU_ROUTE => "runtime_query",
        _ => "compile_target",
    }
}

fn reason(route: &str, kind: &str) -> &'static str {
    match kind {
        "type_present" => "dtype_not_present",
        "library_accelerated" => "library_acceleration_not_supported",
        "native_matrix_core_on_this_device" if route == ROUTE => {
            "native_matrix_core_not_attested_for_selected_manual_mma_route"
        }
        "native_matrix_core_on_this_device" => "native_matrix_core_not_supported_on_this_device",
        _ => "target_identity_not_observed",
    }
}

pub(super) fn value(
    observation: &crate::engine::capability_observation::BurnExecutedCapabilityObservation,
    row: &CapabilityPredicateRegistration,
) -> kamerton_contracts::v1::CapabilityAnswer {
    use kamerton_contracts::v1::CapabilityAnswer::Proven;
    if route(&observation.backend_id).as_deref() != Ok(row.provider_route_id()) {
        return kamerton_contracts::v1::CapabilityAnswer::NotClaimed;
    }
    let Some(dtype) = row.dtype() else {
        return match row.predicate_kind() {
            TARGET => Proven(true),
            _ => kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
        };
    };
    let values = crate::engine::capability_observation::dtype_values(observation);
    DTYPES
        .iter()
        .position(|entry| *entry == dtype)
        .zip(
            KINDS
                .iter()
                .position(|entry| *entry == row.predicate_kind()),
        )
        .map_or(
            kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
            |(dtype, kind)| values[dtype][kind],
        )
}

pub(super) fn missing_proof(row: &CapabilityPredicateRegistration) -> &'static str {
    match row.predicate_kind() {
        "type_present" => {
            "No bound storage witness was executed for this dtype on the selected Burn route."
        }
        "library_accelerated" => {
            "No bound library projection witness was executed for this dtype on the selected Burn route."
        }
        _ => {
            "The selected Burn route has no bound emitted-instruction or executed-counter proof establishing native matrix-unit use or non-use for this dtype."
        }
    }
}
