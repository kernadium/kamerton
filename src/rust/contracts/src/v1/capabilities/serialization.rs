//! Exact protocol JSON projection of validated capability records.

use super::model::{
    CacheCapacity, CacheHierarchy, CacheLevel, CapabilitiesResult, CapabilityDeviceKey,
    CapabilityDeviceRow, CapabilityEvidenceKind, CapabilityEvidenceReference, CapabilityFactSlot,
    CapabilityPredicateReference, CapabilityPredicateRow, CapabilityTopology, DtypeCapabilityRow,
    InstructionRoute, NativeMatrixTileShape, TargetIdentity, evidence_kind,
};
use crate::v1::ProtocolJsonValue;

pub(crate) fn capabilities_to_json(result: &CapabilitiesResult) -> ProtocolJsonValue {
    let mut fields = vec![
        (
            "dtype_denominator_id",
            string(result.dtype_denominator_id()),
        ),
        (
            "device_rows",
            array(result.device_rows().iter().map(device_row_to_json)),
        ),
        (
            "predicate_rows",
            array(result.predicate_rows().iter().map(predicate_row_to_json)),
        ),
        (
            "selftest_fixture_roster_sha256",
            string(result.selftest_fixture_roster_sha256()),
        ),
        (
            "training_state_residency",
            result.training_state_residency().to_protocol_json(),
        ),
        (
            "repeatability",
            result
                .training_state_residency()
                .default_repeatability_to_protocol_json(),
        ),
    ];
    if let Some(observed) = result.resident_forward_sequence() {
        fields.push(("resident_forward_sequence", observed.to_protocol_json()));
    }
    object(fields)
}

fn device_row_to_json(row: &CapabilityDeviceRow) -> ProtocolJsonValue {
    let mut fields = device_key_fields(row.device_key());
    fields.extend([
        ("topology", topology_to_json(row.topology())),
        (
            "dtype_capabilities",
            array(row.dtype_capabilities().iter().map(dtype_row_to_json)),
        ),
        (
            "instruction_routes",
            array(
                row.instruction_routes()
                    .iter()
                    .map(instruction_route_to_json),
            ),
        ),
    ]);
    object(fields)
}

fn predicate_row_to_json(row: &CapabilityPredicateRow) -> ProtocolJsonValue {
    let mut fields = device_key_fields(row.device_key());
    fields.extend([
        ("predicate_id", string(row.predicate_id())),
        ("predicate_value", row.predicate_value().to_protocol_json()),
        (
            "evidence_reference",
            row.evidence_reference()
                .map_or(ProtocolJsonValue::Null, evidence_to_json),
        ),
    ]);
    if let Some(missing_proof) = row.missing_proof() {
        fields.push(("missing_proof", string(missing_proof)));
    }
    object(fields)
}

fn target_identity_to_json(identity: &TargetIdentity) -> ProtocolJsonValue {
    object([
        ("scheme", string(identity.scheme())),
        ("value", string(identity.value())),
    ])
}

/// Projects the existing closed observed device identity without deriving hardware facts.
pub fn device_key_to_json(key: &CapabilityDeviceKey) -> ProtocolJsonValue {
    object(device_key_fields(key))
}

fn device_key_fields(key: &CapabilityDeviceKey) -> Vec<(&'static str, ProtocolJsonValue)> {
    vec![
        ("engine_id", string(key.engine_id())),
        ("backend_id", string(key.backend_id())),
        ("provider_id", string(key.provider_id())),
        ("device_id", string(key.device_id())),
        (
            "target_identity",
            target_identity_to_json(key.target_identity()),
        ),
    ]
}

fn predicate_reference_to_json(reference: &CapabilityPredicateReference) -> ProtocolJsonValue {
    object([
        ("predicate_id", string(reference.predicate_id())),
        (
            "predicate_value",
            ProtocolJsonValue::Boolean(reference.predicate_value()),
        ),
    ])
}

pub(crate) fn evidence_to_json(evidence: &CapabilityEvidenceReference) -> ProtocolJsonValue {
    let mut fields = vec![
        ("provenance_class", string(evidence.provenance_class())),
        ("evidence_path", string(evidence.evidence_path())),
        (
            "evidence_media_type",
            string(evidence.evidence_media_type()),
        ),
        (
            "evidence_byte_count",
            string(evidence.evidence_byte_count()),
        ),
        ("evidence_sha256", string(evidence.evidence_sha256())),
        (
            "evidence_json_pointer",
            string(evidence.evidence_json_pointer()),
        ),
        (
            "producer_argv",
            array(evidence.producer_argv().iter().map(|value| string(value))),
        ),
        (
            "producer_exit_code",
            number(evidence.producer_exit_code().to_string()),
        ),
        (
            "producer_identity_sha256",
            string(evidence.producer_identity_sha256()),
        ),
    ];
    match evidence_kind(evidence) {
        CapabilityEvidenceKind::RuntimeQuery {
            query_id,
            executed_device_identity,
        } => {
            fields.push(("query_id", string(query_id)));
            fields.push((
                "executed_device_identity",
                device_key_to_json(executed_device_identity),
            ));
        }
        CapabilityEvidenceKind::CompileTarget {
            target_identity,
            capability_predicate,
        } => {
            fields.push(("target_identity", target_identity_to_json(target_identity)));
            fields.push((
                "capability_predicate",
                predicate_reference_to_json(capability_predicate),
            ));
        }
        CapabilityEvidenceKind::MeasuredForNamedTarget {
            named_target_id,
            measurement_id,
            owner,
            expiry,
            hardware_debt_registry_entry,
        } => {
            fields.push(("named_target_id", string(named_target_id)));
            fields.push(("measurement_id", string(measurement_id)));
            fields.push(("owner", string(owner)));
            fields.push(("expiry", string(expiry)));
            fields.push((
                "hardware_debt_registry_entry",
                string(hardware_debt_registry_entry),
            ));
        }
    }
    object(fields)
}

fn topology_to_json(topology: &CapabilityTopology) -> ProtocolJsonValue {
    object([
        (
            "compute_unit_count",
            string_fact_to_json(topology.compute_unit_count()),
        ),
        ("wave_width", string_fact_to_json(topology.wave_width())),
        (
            "cache_hierarchy",
            cache_hierarchy_to_json(topology.cache_hierarchy()),
        ),
        (
            "shared_memory_size",
            string_fact_to_json(topology.shared_memory_size()),
        ),
    ])
}

fn cache_hierarchy_to_json(hierarchy: &CacheHierarchy) -> ProtocolJsonValue {
    object([
        ("l1", cache_level_to_json(hierarchy.l1())),
        ("l2", cache_level_to_json(hierarchy.l2())),
        ("llc", cache_level_to_json(hierarchy.llc())),
    ])
}

fn cache_level_to_json(level: &CacheLevel) -> ProtocolJsonValue {
    object([
        (
            "capacity",
            fact_slot_to_json(level.capacity(), cache_capacity_to_json),
        ),
        ("line_size", string_fact_to_json(level.line_size())),
    ])
}

fn cache_capacity_to_json(value: &CacheCapacity) -> ProtocolJsonValue {
    object([
        ("bytes_per_instance", string(value.bytes_per_instance())),
        ("instance_count", string(value.instance_count())),
        ("sharing_scope_id", string(value.sharing_scope_id())),
    ])
}

fn dtype_row_to_json(row: &DtypeCapabilityRow) -> ProtocolJsonValue {
    object([
        ("dtype", string(row.dtype())),
        ("type_present", row.type_present().to_protocol_json()),
        (
            "library_accelerated",
            row.library_accelerated().to_protocol_json(),
        ),
        (
            "native_matrix_core_on_this_device",
            row.native_matrix_core_on_this_device().to_protocol_json(),
        ),
    ])
}

fn instruction_route_to_json(route: &InstructionRoute) -> ProtocolJsonValue {
    object([
        ("dtype", string(route.dtype())),
        (
            "instruction_mechanism",
            string(route.instruction_mechanism()),
        ),
        ("mechanism_kind", string(route.mechanism_kind())),
        ("claimed", ProtocolJsonValue::Boolean(route.claimed())),
        (
            "native_matrix_tile_shapes",
            fact_slot_to_json(route.native_matrix_tile_shapes(), |shapes| {
                array(shapes.iter().map(tile_shape_to_json))
            }),
        ),
    ])
}

fn tile_shape_to_json(shape: &NativeMatrixTileShape) -> ProtocolJsonValue {
    object([
        ("m", string(shape.rows())),
        ("n", string(shape.columns())),
        ("k", string(shape.inner())),
    ])
}

fn string_fact_to_json(slot: &CapabilityFactSlot<Box<str>>) -> ProtocolJsonValue {
    fact_slot_to_json(slot, |value| string(value))
}

fn fact_slot_to_json<T>(
    slot: &CapabilityFactSlot<T>,
    value_to_json: impl FnOnce(&T) -> ProtocolJsonValue,
) -> ProtocolJsonValue {
    match slot {
        CapabilityFactSlot::Reported { value, provenance } => object([
            ("slot_state", string("reported")),
            ("value", value_to_json(value)),
            ("provenance", evidence_to_json(provenance)),
        ]),
        CapabilityFactSlot::NotExposed {
            reason_code,
            non_exposure_evidence,
        } => object([
            ("slot_state", string("not_exposed")),
            ("reason_code", string(reason_code)),
            (
                "non_exposure_evidence",
                evidence_to_json(non_exposure_evidence),
            ),
        ]),
        CapabilityFactSlot::NotApplicable {
            reason_code,
            route_predicate,
        } => object([
            ("slot_state", string("not_applicable")),
            ("reason_code", string(reason_code)),
            (
                "route_predicate",
                predicate_reference_to_json(route_predicate),
            ),
        ]),
    }
}

fn object_from_iter(
    fields: impl IntoIterator<Item = (&'static str, ProtocolJsonValue)>,
) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        fields
            .into_iter()
            .map(|(name, value)| (name.into(), value))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    )
}

pub(crate) fn object(
    fields: impl IntoIterator<Item = (&'static str, ProtocolJsonValue)>,
) -> ProtocolJsonValue {
    object_from_iter(fields)
}

pub(crate) fn array(values: impl IntoIterator<Item = ProtocolJsonValue>) -> ProtocolJsonValue {
    ProtocolJsonValue::Array(values.into_iter().collect::<Vec<_>>().into_boxed_slice())
}

pub(crate) fn string(value: &str) -> ProtocolJsonValue {
    ProtocolJsonValue::String(value.into())
}

pub(crate) fn number(value: String) -> ProtocolJsonValue {
    ProtocolJsonValue::Number(value.into_boxed_str())
}
