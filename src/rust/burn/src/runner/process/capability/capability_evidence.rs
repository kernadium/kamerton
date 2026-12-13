//! Self-contained canonical evidence from actual Burn observations, without public admission.

use crate::engine::capability_observation::{
    BurnCapabilityWitness, BurnExecutedCapabilityObservation,
};
use kamerton_contracts::v1::{
    CapabilityDeviceKey, CapabilityRegistry, ProtocolJsonValue, canonicalize_protocol_json,
    project_capability_device_key,
    snapshot_json::{array, object, string},
};

pub(super) const FACTS: [&str; 9] = [
    "compute_unit_count",
    "wave_width",
    "shared_memory_size",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
];
pub(super) const NOT_EXPOSED: &str = "runtime_query_not_exposed";

pub(super) fn fact_values(observation: &BurnExecutedCapabilityObservation) -> [Option<u64>; 9] {
    let fixed_wave = (observation.plane_width.0 > 0
        && observation.plane_width.0 == observation.plane_width.1)
        .then_some(u64::from(observation.plane_width.0));
    [
        observation
            .compute_units
            .filter(|count| *count > 0)
            .map(u64::from),
        fixed_wave,
        (observation.shared_memory_bytes > 0).then_some(observation.shared_memory_bytes as u64),
        None,
        None,
        None,
        None,
        None,
        None,
    ]
}

pub(super) fn serialize(
    observation: &BurnExecutedCapabilityObservation,
    device: &CapabilityDeviceKey,
    producer: &str,
    registry: &CapabilityRegistry,
) -> Result<Vec<u8>, String> {
    crate::engine::capability_observation::validate(observation).map_err(str::to_owned)?;
    let predicates = registry.registrations().iter().map(|row| {
        object(vec![
            ("predicate_id", string(row.predicate_id())),
            (
                "predicate_value",
                super::capability_registry::value(observation, row).to_protocol_json(),
            ),
        ])
    });
    let mut fields = vec![
        ("schema", string("kamerton.burn_capability_evidence/v1")),
        ("device_key", project_capability_device_key(device)),
        ("producer_identity_sha256", string(producer)),
        ("predicates", array(predicates)),
        ("topology_queries", topology_queries(observation)),
        ("runtime_observation", runtime_observation(observation)),
        (
            "loaded_runtime_libraries",
            array(
                observation
                    .runtime_libraries
                    .iter()
                    .map(|(path, sha256, byte_count)| {
                        object(vec![
                            ("canonical_path", string(path)),
                            ("sha256", string(sha256)),
                            ("byte_count", string(byte_count)),
                        ])
                    }),
            ),
        ),
        (
            "hip_runtime_version",
            observation
                .hip_runtime_version
                .map_or(ProtocolJsonValue::Null, string),
        ),
        (
            "storage_witnesses",
            array(observation.storage.iter().map(witness)),
        ),
        ("projection_witness", witness(&observation.projection)),
        (
            "fp32_projection_witness",
            observation
                .fp32_projection
                .as_ref()
                .map_or(ProtocolJsonValue::Null, witness),
        ),
    ];
    if let Some(observed) = &observation.resident_forward_sequence {
        fields.push(("resident_forward_sequence", observed.to_protocol_json()));
    }
    canonicalize_protocol_json(&object(fields)).map_err(|error| error.to_string())
}

fn topology_queries(observation: &BurnExecutedCapabilityObservation) -> ProtocolJsonValue {
    array(
        FACTS
            .into_iter()
            .zip(fact_values(observation))
            .map(|(name, value)| {
                let mut row = vec![("fact_id", string(name))];
                match value {
                    Some(value) => row.push(("value", string(value))),
                    None => row.extend([
                        ("query_result", string("not_exposed")),
                        ("reason_code", string(NOT_EXPOSED)),
                    ]),
                }
                object(row)
            }),
    )
}

fn runtime_observation(observation: &BurnExecutedCapabilityObservation) -> ProtocolJsonValue {
    object(vec![
        (
            "native_configuration",
            observation.native_configuration.as_ref().map_or(
                ProtocolJsonValue::Null,
                kamerton_native_inputs::NativeConfigurationInputs::protocol_json,
            ),
        ),
        (
            "hip_compilation_inputs",
            observation.hip_compilation_inputs.as_ref().map_or(
                ProtocolJsonValue::Null,
                kamerton_native_inputs::HipCompilationInputs::protocol_json,
            ),
        ),
        ("device_name", string(&observation.device_name)),
        ("fingerprint", string(&observation.fingerprint)),
        (
            "target_identity_source",
            string(if observation.backend_id == "burn_flex" {
                "compiler_target_architecture_not_runtime_cpu_classification"
            } else {
                "observed_hip_runtime_compilation_fingerprint"
            }),
        ),
        ("projection_route", projection_route(observation)),
        (
            "compiler_selection",
            compiler_selection(&observation.backend_id),
        ),
        (
            "library_projection_selector",
            string(crate::engine::projection::requested_projection_route(
                &observation.backend_id,
            )),
        ),
        (
            "native_instruction_evidence",
            string(if observation.backend_id == "burn_flex" {
                "cpu_backend_no_matrix_core_route"
            } else {
                "not_observed_for_current_upgraded_route"
            }),
        ),
        ("selected_device_ordinal", string(0)),
        (
            "compiler_contraction",
            string(if observation.backend_id == "burn_flex" {
                "cpu_library_compiler_route_no_emitted_isa_attestation"
            } else {
                "pinned_cpp_instcombine_explicit_fma_and_hiprtc_O3_source_known_executed_contraction_not_observed"
            }),
        ),
        (
            "runtime_registered",
            array(
                observation
                    .runtime_registered
                    .map(ProtocolJsonValue::Boolean),
            ),
        ),
        ("plane_width_min", string(observation.plane_width.0)),
        ("plane_width_max", string(observation.plane_width.1)),
    ])
}

pub(super) fn compiler_selection(backend: &str) -> ProtocolJsonValue {
    if !matches!(backend, "burn_rocm" | "burn_flex") {
        return object(vec![
            ("requested", string("backend_not_selected")),
            ("resolved", string("backend_not_selected")),
        ]);
    }
    if backend == "burn_rocm" {
        kamerton_runner_support::hip_compiler_selection_evidence(resolved_hip_compiler())
    } else {
        kamerton_runner_support::compiler_selection_evidence(
            kamerton_runner_support::CompilerSelectionEvidence {
                requested: "burn_flex_native",
                resolved: "burn_flex_native",
                resolution_source: "explicit_burn_flex_backend",
                selection_reason: "explicit_CPU_backend_not_a_GPU_fallback",
            },
        )
    }
}

fn resolved_hip_compiler() -> &'static str {
    #[cfg(feature = "rocm")]
    {
        match burn_cubecl::cubecl::hip::compiler::HipBackend::default() {
            burn_cubecl::cubecl::hip::compiler::HipBackend::Cpp => "hip_cpp",
            burn_cubecl::cubecl::hip::compiler::HipBackend::Llvm => "hip_llvm_amdgpu",
        }
    }
    #[cfg(not(feature = "rocm"))]
    "hip_compiler_not_compiled"
}

fn projection_route(observation: &BurnExecutedCapabilityObservation) -> ProtocolJsonValue {
    object(vec![
        (
            "requested",
            string(crate::engine::projection::requested_projection_route(
                &observation.backend_id,
            )),
        ),
        (
            "resolved",
            string(
                crate::engine::projection::resolved_bfloat16_projection_route(
                    &observation.backend_id,
                ),
            ),
        ),
        (
            "explicit_bf16_strategy_request",
            string(
                crate::engine::projection::resolved_bfloat16_projection_route(
                    &observation.backend_id,
                ),
            ),
        ),
        (
            "selection_reason",
            string(if observation.backend_id == "burn_rocm" {
                "public_manual_MMA_BF16_qualification_plain_exact_wiring_separate_default_rocWMMA_type_mismatch_retained"
            } else {
                "unchanged_CPU_library_route"
            }),
        ),
        (
            "resolution_source",
            string("source_selected_strategy_not_emitted_instruction_attestation"),
        ),
        (
            "fp32_input_strategy",
            string("unchanged_library_default_resolved_kernel_not_observable"),
        ),
        (
            "default_route_retest_policy",
            string(if observation.backend_id == "burn_rocm" {
                "each_CubeCL_compiler_or_ROCm_upgrade_return_only_after_default_passes_full_tests"
            } else {
                "not_applicable_to_explicit_CPU_route"
            }),
        ),
        (
            "native_matrix_route_use",
            if observation.backend_id == "burn_flex" {
                ProtocolJsonValue::Boolean(false)
            } else {
                ProtocolJsonValue::Null
            },
        ),
        (
            "native_matrix_route_evidence",
            string(if observation.backend_id == "burn_flex" {
                "cpu_backend_no_matrix_core_route"
            } else {
                "requested_manual_MMA_source_route_executed_ISA_not_attested_plain_wiring_not_matrix_evidence"
            }),
        ),
    ])
}

fn witness(value: &BurnCapabilityWitness) -> ProtocolJsonValue {
    let bits = |values: &[u32]| array(values.iter().map(|value| string(format!("0x{value:08x}"))));
    object(vec![
        ("expected_bits", bits(&value.expected_bits)),
        (
            "observed_bits",
            value
                .observed_bits
                .as_ref()
                .map_or(ProtocolJsonValue::Null, |values| bits(values)),
        ),
        (
            "error",
            value.error.as_ref().map_or(ProtocolJsonValue::Null, string),
        ),
    ])
}
