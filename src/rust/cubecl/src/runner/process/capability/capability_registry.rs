//! rust_cubecl's capability predicate registrations: one provider route per offered runtime.
//!
//! A predicate whose value rust_cubecl executes on the queried device is a runtime query; a route this
//! build does not contain, and the Rust target triple fixed at build time, are compile targets.

use kamerton_contracts::v1::{
    CapabilityContractError, CapabilityPredicateRegistration,
    CapabilityPredicateRegistrationValues, CapabilityRegistry,
};

use crate::engine::CubeClRuntimeRoute;

pub(super) const ENGINE_ID: &str = "rust_cubecl";
pub(super) const DATA_TYPES: [&str; 2] = ["bf16", "fp32"];
pub(super) const DTYPE_KINDS: [&str; 3] = [
    "type_present",
    "library_accelerated",
    "native_matrix_core_on_this_device",
];
pub(super) const STRICT_SCALAR: &str = "execution_environment_strict_scalar_semantics";
pub(super) const SHARED_MEMORY: &str = "software_managed_shared_memory_route_present";
pub(super) const TARGET_IDENTITY: &str = "target_identity_observed";
pub(super) const VECTOR: &str = "vector_instruction_route_present";
/// Provider-wide predicates other than strict scalar semantics, in predicate-id order.
pub(super) const PROVIDER_KINDS: [&str; 3] = [SHARED_MEMORY, TARGET_IDENTITY, VECTOR];
const ROUTES: &[CubeClRuntimeRoute] = &[
    #[cfg(test)]
    CubeClRuntimeRoute::CpuDiagnostic,
    CubeClRuntimeRoute::HipAccelerator,
];

/// Returns the registered backend identity of one runtime route.
pub(super) const fn backend_id(route: CubeClRuntimeRoute) -> &'static str {
    match route {
        #[cfg(test)]
        CubeClRuntimeRoute::CpuDiagnostic => "cubecl_cpu",
        CubeClRuntimeRoute::HipAccelerator => "cubecl_hip",
    }
}

/// Returns the target-identity scheme the route observes.
pub(super) const fn target_scheme(route: CubeClRuntimeRoute) -> &'static str {
    match route {
        #[cfg(test)]
        CubeClRuntimeRoute::CpuDiagnostic => "rust_target_triple",
        CubeClRuntimeRoute::HipAccelerator => "hip_gcn_arch_name",
    }
}

/// Returns the route-qualified identity of one registered predicate.
pub(super) fn predicate_id(route: CubeClRuntimeRoute, dtype: Option<&str>, kind: &str) -> String {
    let provider = provider_route(route);
    dtype.map_or_else(
        || format!("{provider}.{kind}"),
        |dtype| format!("{provider}.{dtype}.{kind}"),
    )
}

/// Returns every rust_cubecl registration for both runtime routes.
pub(super) fn registry() -> Result<CapabilityRegistry, CapabilityContractError> {
    let mut registrations = Vec::new();
    for &route in ROUTES {
        for kind in [STRICT_SCALAR, SHARED_MEMORY, TARGET_IDENTITY, VECTOR] {
            registrations.push(registration(route, None, kind)?);
        }
        for dtype in DATA_TYPES {
            for kind in DTYPE_KINDS {
                registrations.push(registration(route, Some(dtype), kind)?);
            }
        }
    }
    CapabilityRegistry::new(registrations)
}

/// Returns the provider route identity that qualifies every predicate of one runtime route.
pub(super) fn provider_route(route: CubeClRuntimeRoute) -> String {
    format!("{ENGINE_ID}.{}.project_owned_cubecl", backend_id(route))
}

fn registration(
    route: CubeClRuntimeRoute,
    dtype: Option<&str>,
    kind: &str,
) -> Result<CapabilityPredicateRegistration, CapabilityContractError> {
    CapabilityPredicateRegistration::new(CapabilityPredicateRegistrationValues {
        provider_route_id: provider_route(route).into_boxed_str(),
        dtype: dtype.map(Into::into),
        predicate_kind: kind.into(),
        predicate_id: predicate_id(route, dtype, kind).into_boxed_str(),
        evaluation_classification: classification(route, dtype, kind).into(),
        unsupported_reason_code: unsupported_reason(kind).into(),
    })
}

/// Executed predicates are runtime queries: the host strict scalar battery, the observed HIP
/// architecture, and the bf16 and binary32 storage witnesses. Everything else is a build fact.
fn classification(route: CubeClRuntimeRoute, dtype: Option<&str>, kind: &str) -> &'static str {
    let executed = match (dtype, kind) {
        (None, STRICT_SCALAR) | (Some("bf16" | "fp32"), "type_present") => true,
        (None, TARGET_IDENTITY) => route == CubeClRuntimeRoute::HipAccelerator,
        _ => false,
    };
    if executed {
        "runtime_query"
    } else {
        "compile_target"
    }
}

/// Returns the registration-owned reason a false value of this predicate kind refuses with.
pub(super) fn unsupported_reason(kind: &str) -> &'static str {
    match kind {
        STRICT_SCALAR => "strict_scalar_semantics_not_supported",
        SHARED_MEMORY => "software_managed_shared_memory_route_not_supported",
        TARGET_IDENTITY => "target_identity_not_observed",
        VECTOR => "vector_instruction_route_not_supported",
        "type_present" => "dtype_not_present",
        "library_accelerated" => "library_acceleration_not_supported",
        _ => "native_matrix_core_not_supported_on_this_device",
    }
}
