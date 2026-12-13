//! Canonical self-contained evidence bytes for the Rust educational capability query.

use kamerton_contracts::v1::{
    CapabilityDeviceKey, ProtocolJsonValue, canonicalize_protocol_json,
    project_capability_device_key,
    snapshot_json::{array, object, string},
};

use crate::engine::EducationalCapabilitySnapshot;

const ROUTE: &str = "rust_educational.cpu_scalar.project_owned_scalar";
const STRICT_PREDICATE_ID: &str = "rust_educational.cpu_scalar.project_owned_scalar.execution_environment_strict_scalar_semantics";
const NOT_EXPOSED: &str = "runtime_query_not_exposed";
const TOPOLOGY_FACTS: [&str; 7] = [
    "compute_unit_count",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
];

pub(in crate::runner) fn serialize(
    snapshot: &EducationalCapabilitySnapshot,
    device: &CapabilityDeviceKey,
    producer_sha256: &str,
) -> Result<Vec<u8>, super::capability_result::CapabilityProductError> {
    let dtype_rows = snapshot.data_type_capabilities().iter().map(|row| {
        object(vec![
            ("dtype", string(row.data_type().identifier())),
            (
                "library_accelerated",
                super::capability_result::dtype::answer(
                    snapshot,
                    row.data_type().identifier(),
                    "library_accelerated",
                )
                .to_protocol_json(),
            ),
            (
                "native_matrix_core_on_this_device",
                super::capability_result::dtype::answer(
                    snapshot,
                    row.data_type().identifier(),
                    "native_matrix_core_on_this_device",
                )
                .to_protocol_json(),
            ),
            ("type_present", boolean(row.type_present())),
        ])
    });
    let provider_rows = [
        (
            "software_managed_shared_memory_route_present",
            snapshot.software_managed_shared_memory_route_present(),
        ),
        (
            "vector_instruction_route_present",
            snapshot.vector_instruction_route_present(),
        ),
    ]
    .into_iter()
    .map(|(kind, value)| {
        object(vec![
            ("predicate_id", string(format!("{ROUTE}.{kind}"))),
            ("predicate_value", boolean(value)),
        ])
    });
    let topology_rows = TOPOLOGY_FACTS.into_iter().map(|fact| {
        object(vec![
            ("fact_id", string(fact)),
            ("query_result", string("not_exposed")),
            ("reason_code", string(NOT_EXPOSED)),
        ])
    });
    let mut fields = vec![
        ("device_key", project_capability_device_key(device)),
        ("dtype_predicates", array(dtype_rows)),
        (
            "predicate_value",
            boolean(snapshot.strict_scalar_semantics_supported()),
        ),
        ("predicate_id", string(STRICT_PREDICATE_ID)),
        ("producer_identity_sha256", string(producer_sha256)),
        ("provider_predicates", array(provider_rows)),
        ("schema", string("kamerton.rust_capability_evidence/v1")),
        (
            "strict_scalar_provider_identity",
            snapshot
                .strict_scalar_provider_identity()
                .map_or(ProtocolJsonValue::Null, string),
        ),
        ("topology_queries", array(topology_rows)),
    ];
    let registry = super::capability_result::registry()?;
    fields.extend(super::capability_strict_scalar::fields(
        snapshot,
        registry.require(STRICT_PREDICATE_ID)?,
    )?);
    canonicalize_protocol_json(&object(fields)).map_err(Into::into)
}

const fn boolean(value: bool) -> ProtocolJsonValue {
    ProtocolJsonValue::Boolean(value)
}
