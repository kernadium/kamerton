//! Canonical, self-contained evidence bytes for one executed rust_cubecl capability query.
//!
//! The artifact records every predicate value the result cites, the executed storage witnesses
//! behind dtype presence, the host strict scalar assessment, and the runtime's own dtype
//! registration, so a reader can tell "the framework cannot" apart from "rust_cubecl has not".

use kamerton_contracts::v1::{
    CapabilityDeviceKey, ProtocolJsonValue, canonicalize_protocol_json,
    project_capability_device_key,
};

use crate::engine::{CubeClCapabilitySnapshot, CubeClRuntimeRoute, CubeClStorageWitness};
use crate::library_matmul::{PinnedStrategy, ProjectionRoute};

use super::capability_registry::{
    PROVIDER_KINDS, SHARED_MEMORY, STRICT_SCALAR, TARGET_IDENTITY, predicate_id,
};
use super::capability_result::CapabilityProductError;
use super::snapshot_json::{array, object, string};

pub(super) const SCHEMA: &str = "kamerton.rust_cubecl_capability_evidence/v1";
pub(super) const NOT_EXPOSED: &str = "runtime_query_not_exposed";
/// Fixed topology fact order; compute units are optional and shared capacity is queried.
pub(super) const TOPOLOGY_FACTS: [&str; 8] = [
    "compute_unit_count",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
    "shared_memory_size",
];
const WITNESS_OPERATION: &str = "engine.forward.residual";

/// Returns the value of one provider-wide predicate other than strict scalar semantics.
pub(super) fn provider_predicate_value(snapshot: &CubeClCapabilitySnapshot, kind: &str) -> bool {
    match kind {
        SHARED_MEMORY => snapshot.software_managed_shared_memory_route_present(),
        TARGET_IDENTITY => snapshot.target_observation().is_some(),
        _ => snapshot.vector_instruction_route_present(),
    }
}

pub(super) fn serialize(
    snapshot: &CubeClCapabilitySnapshot,
    device: &CapabilityDeviceKey,
    producer_sha256: &str,
) -> Result<Vec<u8>, CapabilityProductError> {
    let route = snapshot.route();
    let providers = PROVIDER_KINDS.map(|kind| {
        object(vec![
            ("predicate_id", string(predicate_id(route, None, kind))),
            (
                "predicate_value",
                boolean(provider_predicate_value(snapshot, kind)),
            ),
        ])
    });
    let witnesses = snapshot.storage_witnesses().into_iter().flatten();
    let registry = super::capability_registry::registry()?;
    let registration = registry.require(&predicate_id(route, None, STRICT_SCALAR))?;
    let mut fields = super::capability_strict_scalar::fields(snapshot, registration)?;
    fields.extend(vec![
        ("device_key", project_capability_device_key(device)),
        ("dtype_predicates", array(dtype_rows(snapshot))),
        (
            "predicate_id",
            string(predicate_id(route, None, STRICT_SCALAR)),
        ),
        (
            "predicate_value",
            boolean(snapshot.strict_scalar_semantics_supported()),
        ),
        ("producer_identity_sha256", string(producer_sha256)),
        ("provider_predicates", array(providers)),
        ("runtime_observation", runtime_observation(snapshot)),
        ("schema", string(SCHEMA)),
        ("storage_witnesses", array(witnesses.map(witness_row))),
        (
            "strict_scalar_provider_identity",
            snapshot
                .strict_scalar_provider_identity()
                .map_or(ProtocolJsonValue::Null, string),
        ),
        (
            "topology_queries",
            array(TOPOLOGY_FACTS.into_iter().map(|fact| {
                let value = match fact {
                    "compute_unit_count" => snapshot
                        .topology()
                        .compute_unit_count()
                        .map(|count| count.to_string()),
                    "shared_memory_size" => Some(
                        snapshot
                            .topology()
                            .max_shared_memory_byte_count()
                            .to_string(),
                    ),
                    _ => None,
                };
                topology_row(fact, value)
            })),
        ),
    ]);
    canonicalize_protocol_json(&object(fields)).map_err(Into::into)
}

fn dtype_rows(snapshot: &CubeClCapabilitySnapshot) -> impl Iterator<Item = ProtocolJsonValue> {
    snapshot.data_type_capabilities().iter().map(|row| {
        object(vec![
            ("dtype", string(row.data_type().identifier())),
            (
                "library_accelerated",
                super::capability_result::dtype_answer(
                    snapshot,
                    row.data_type().identifier(),
                    "library_accelerated",
                )
                .to_protocol_json(),
            ),
            (
                "native_matrix_core_on_this_device",
                super::capability_result::dtype_answer(
                    snapshot,
                    row.data_type().identifier(),
                    "native_matrix_core_on_this_device",
                )
                .to_protocol_json(),
            ),
            (
                "type_present",
                super::capability_result::dtype_answer(
                    snapshot,
                    row.data_type().identifier(),
                    "type_present",
                )
                .to_protocol_json(),
            ),
        ])
    })
}

/// The runtime's own identity and buffer registration, reported beside rust_cubecl's executed facts.
fn runtime_observation(snapshot: &CubeClCapabilitySnapshot) -> ProtocolJsonValue {
    let registered = snapshot
        .data_type_capabilities()
        .iter()
        .filter(|row| row.runtime_type_registered())
        .map(|row| string(row.data_type().identifier()));
    object(vec![
        (
            "hip_compilation_inputs",
            snapshot.hip_compilation_inputs().map_or(
                ProtocolJsonValue::Null,
                kamerton_native_inputs::HipCompilationInputs::protocol_json,
            ),
        ),
        ("compiler_selection", compiler_selection(snapshot.route())),
        (
            "compiler_contraction",
            string(if snapshot.route() == CubeClRuntimeRoute::HipAccelerator {
                "pinned_cpp_instcombine_explicit_fma_and_hiprtc_O3_source_known_executed_contraction_not_observed"
            } else {
                "pinned_cpu_llvm_instcombine_explicit_fma_no_fast_math_flags_source_known"
            }),
        ),
        (
            "denormal_mode",
            string("executed_route_mode_not_observed_subnormal_acceptance_required"),
        ),
        ("projection_routes", projection_routes(snapshot)),
        (
            "compilation_fingerprint",
            string(snapshot.compilation_fingerprint()),
        ),
        ("device_name", string(snapshot.device_name())),
        ("registered_buffer_dtypes", array(registered)),
        ("runtime_name", string(snapshot.route().runtime_name())),
    ])
}

/// How each storage dtype's projections run: the library strategy the source selects from the
/// device's queried matrix-unit configurations. This is route evidence, not emitted-instruction
/// proof; the matrix-unit answers stay `not_claimed` until that proof is bound.
fn projection_routes(snapshot: &CubeClCapabilitySnapshot) -> ProtocolJsonValue {
    let rows = snapshot.data_type_capabilities().iter();
    array(rows.zip(snapshot.projection_routes()).map(|(row, route)| {
        let (strategy, operands) = match route {
            ProjectionRoute::AsStored(strategy) => (strategy.route(), "as_stored"),
            ProjectionRoute::Binary32Copies => (
                PinnedStrategy::RegisterTiles.route(),
                "binary32_copies_on_the_cpu_test_runtime",
            ),
            ProjectionRoute::Refused => ("refused", "no_bf16_to_fp32_matrix_unit_configuration"),
        };
        object(vec![
            ("dtype", string(row.data_type().identifier())),
            ("strategy", string(strategy)),
            ("operands", string(operands)),
            ("accumulator_dtype", string("fp32")),
            (
                "blueprint",
                string("library_selection_halved_until_queried_max_shared_memory_size_fits"),
            ),
            (
                "resolution_source",
                string("source_selected_strategy_not_emitted_instruction_attestation"),
            ),
            // Nothing is autotuned, so no tuning choice exists to save or replay.
            ("tuning", string("pinned_strategy_no_autotune")),
        ])
    }))
}

pub(super) fn compiler_selection(route: CubeClRuntimeRoute) -> ProtocolJsonValue {
    let resolved = super::runtime_adapter::resolved_compiler(route);
    if route == CubeClRuntimeRoute::HipAccelerator {
        kamerton_runner_support::hip_compiler_selection_evidence(resolved)
    } else {
        kamerton_runner_support::compiler_selection_evidence(
            kamerton_runner_support::CompilerSelectionEvidence {
                requested: "cubecl_cpu_llvm",
                resolved,
                resolution_source: "explicit_test_CPU_runtime",
                selection_reason: "development_only_CPU_runtime_not_a_shipped_route",
            },
        )
    }
}

fn witness_row(witness: &CubeClStorageWitness) -> ProtocolJsonValue {
    let observed = witness
        .observed_bits()
        .map_or(ProtocolJsonValue::Null, bits_array);
    object(vec![
        ("dtype", string(witness.data_type().identifier())),
        (
            "expected_binary32_bits",
            bits_array(witness.expected_bits()),
        ),
        ("left_binary32_bits", bits_array(witness.left_bits())),
        ("observed_binary32_bits", observed),
        ("operation", string(WITNESS_OPERATION)),
        ("passed", boolean(witness.passed())),
        ("right_binary32_bits", bits_array(witness.right_bits())),
    ])
}

fn bits_array(bits: &[u32]) -> ProtocolJsonValue {
    array(bits.iter().map(|value| string(format!("{value:08x}"))))
}

fn topology_row(fact: &str, value: Option<String>) -> ProtocolJsonValue {
    let mut fields = vec![("fact_id", string(fact))];
    match value {
        Some(value) => fields.push(("value", string(value))),
        None => fields.extend([
            ("query_result", string("not_exposed")),
            ("reason_code", string(NOT_EXPOSED)),
        ]),
    }
    object(fields)
}

const fn boolean(value: bool) -> ProtocolJsonValue {
    ProtocolJsonValue::Boolean(value)
}
