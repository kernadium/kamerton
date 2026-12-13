//! Behavior tests for rust_cubecl runtime-owned capability facts.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_contracts::v1::ElementDataType;

use super::{
    CubeClCapabilityError, CubeClRuntimeRoute, executed_presence, hip_architecture_name,
    snapshot_from_properties,
};
use crate::query_capabilities;

#[test]
fn should_report_actual_runtime_facts_when_cpu_capabilities_are_queried()
-> Result<(), Box<dyn Error>> {
    // Given: CubeCL's live CPU runtime and device context.

    // When: rust_cubecl queries runtime-owned identity, topology, and buffer support.
    let observed = query_capabilities(&cubecl::Device::Cpu(CpuDevice))?;

    // Then: bf16/fp32 execution remains distinct from the stable CPU runtime's
    // BF16/F16/F32 type registration (cubecl-cpu 0.11 runtime::register_supported_types).
    // FP16 registration alone does not provide an rust_cubecl executable storage path.
    assert_eq!(observed.route(), CubeClRuntimeRoute::CpuDiagnostic);
    assert_eq!(
        observed.target_observation(),
        Some("x86_64-unknown-linux-gnu")
    );
    assert!(observed.strict_scalar_semantics_supported());
    assert_eq!(observed.route().runtime_name(), "cpu");
    assert!(!observed.device_name().is_empty());
    assert_eq!(
        observed.device_name(),
        cubecl::Device::Cpu(CpuDevice)
            .client()
            .properties()
            .identity
            .name
    );
    assert!(observed.compilation_fingerprint().starts_with("cpu_"));
    let topology = observed.topology();
    assert_eq!(topology.plane_size_minimum(), 1);
    assert_eq!(topology.plane_size_maximum(), 1);
    assert!(topology.max_shared_memory_byte_count() > 0);
    assert!(topology.max_units_per_cube() > 0);
    assert_eq!(topology.compute_unit_count(), None);
    assert!(topology.cpu_core_count().is_some_and(|count| count > 0));
    assert_data_types(&observed, [true, true], [true, true]);
    Ok(())
}

#[test]
fn should_hold_the_known_answers_when_cpu_storage_witnesses_execute() -> Result<(), Box<dyn Error>>
{
    // Given: CubeCL's live CPU runtime.

    // When: rust_cubecl executes its bf16 and binary32 storage witnesses there.
    let observed = query_capabilities(&cubecl::Device::Cpu(CpuDevice))?;

    // Then: each witness observed its known stored answers bit for bit, in denominator order.
    let witnesses = observed
        .storage_witnesses()
        .ok_or("witnesses were not executed")?;
    assert_eq!(
        witnesses.each_ref().map(|witness| witness.data_type()),
        [ElementDataType::BFloat16, ElementDataType::Binary32]
    );
    for witness in witnesses {
        assert_eq!(witness.observed_bits(), Some(&witness.expected_bits()[..]));
        assert!(witness.passed());
    }
    Ok(())
}

#[test]
fn should_report_a_dtype_absent_when_its_witness_stores_another_answer()
-> Result<(), Box<dyn Error>> {
    // Given: one executed witness pair whose bf16 observation differs by one stored code.
    let observed = query_capabilities(&cubecl::Device::Cpu(CpuDevice))?;
    let [bfloat16, binary32] = observed
        .storage_witnesses()
        .ok_or("witnesses were not executed")?
        .clone();
    let mut differing = bfloat16.expected_bits().to_vec();
    differing[1] ^= 0x0001_0000;

    // When: presence is derived from the observations.
    let witnesses = [bfloat16.with_observation(Some(differing)), binary32];
    let presence = [ElementDataType::BFloat16, ElementDataType::Binary32]
        .map(|data_type| executed_presence(&witnesses, data_type));

    // Then: only binary32 stays present; fp16 is never present without a storage path.
    assert_eq!(
        presence,
        [false, true].map(kamerton_contracts::v1::CapabilityAnswer::Proven)
    );
    Ok(())
}

#[test]
fn should_observe_the_exact_architecture_name_when_a_hip_fingerprint_is_read() {
    // Given: CubeCL HIP fingerprints with and without a well-formed architecture name.
    let cases = [
        ("hip-kernel_gfx1151", Some("gfx1151")),
        (
            "hip-kernel_gfx90a:sramecc+:xnack-",
            Some("gfx90a:sramecc+:xnack-"),
        ),
        ("hip-kernel_", None),
        ("hip-kernel_gfx 1151", None),
        ("cpu_x86_64", None),
    ];

    // When: the observation is extracted from each fingerprint.
    let observed = cases.map(|(fingerprint, _)| hip_architecture_name(fingerprint));

    // Then: the exact name is kept, suffixes and case included, and nothing is synthesized.
    assert_eq!(observed, cases.map(|(_, expected)| expected));
}

#[test]
fn should_exclude_unimplemented_facades_when_supported_operations_are_queried()
-> Result<(), Box<dyn Error>> {
    // Given: one live rust_cubecl CPU capability snapshot.
    let observed = query_capabilities(&cubecl::Device::Cpu(CpuDevice))?;

    // When: its source-operation roster is inspected.
    let operations = observed.supported_operations();

    // Then: all six engine atoms, five optimizer operations, and three diagnostics are present.
    assert_eq!(operations.len(), 43);
    for operation in [
        "engine.initialize",
        "engine.forward",
        "engine.backward",
        "engine.load_state",
        "engine.dump_state",
        "engine.query_capabilities",
        "optim.create_state",
        "optim.dump_state",
        "optim.load_state",
        "optim.reset_state",
        "optim.apply_step",
        "tensorpack.write_tensor_pack",
        "diagnostics.inspect",
        "diagnostics.propose_reset_plan",
        "diagnostics.validate_completed_reset",
    ] {
        assert!(observed.supports_operation(operation));
    }
    for operation in ["runner.parse_request", "runner.publish_artifacts"] {
        assert!(!observed.supports_operation(operation));
    }
    Ok(())
}

#[test]
fn should_refuse_capability_snapshot_when_runtime_identity_is_inconsistent() {
    // Given: actual CubeCL CPU properties paired with a contradictory HIP runtime identity.
    let client = cubecl::Device::Cpu(CpuDevice).client();

    // When: the same production boundary validates the mismatched context.
    let observed = snapshot_from_properties("hip", client.properties());

    // Then: it refuses rather than relabeling the CPU compilation target as HIP.
    assert!(matches!(
        observed,
        Err(CubeClCapabilityError::RuntimeFingerprintMismatch {
            runtime_name: "hip",
            ..
        })
    ));
}

#[test]
fn should_refuse_capability_snapshot_when_runtime_route_is_unreviewed() {
    // Given: actual CubeCL CPU properties paired with an unreviewed runtime route.
    let client = cubecl::Device::Cpu(CpuDevice).client();

    // When: the source-capability boundary encounters the unknown identity.
    let observed = snapshot_from_properties("unreviewed", client.properties());

    // Then: it returns the typed unsupported-runtime refusal without extending rust_cubecl's claims.
    assert_eq!(
        observed,
        Err(CubeClCapabilityError::UnsupportedRuntime {
            runtime_name: "unreviewed",
        })
    );
}

#[cfg(feature = "hip")]
#[test]
fn should_report_actual_runtime_facts_when_hip_capabilities_are_queried()
-> Result<(), Box<dyn Error>> {
    use cubecl::hip::AmdDevice;

    // Given: the selected physical AMD device opened through CubeCL HIP.

    // When: rust_cubecl queries the same live client properties used by its graph kernels.
    let observed = query_capabilities(&cubecl::Device::Hip(AmdDevice::default()))?;

    // Then: identity, type storage, and the implemented bf16 graph are physical, while
    // acceleration and instruction claims stay exact.
    assert_eq!(observed.route(), CubeClRuntimeRoute::HipAccelerator);
    assert_eq!(observed.route().runtime_name(), "hip");
    assert!(!observed.device_name().is_empty());
    assert!(
        observed
            .compilation_fingerprint()
            .starts_with("hip-kernel_gfx")
    );
    assert!(observed.topology().plane_size_minimum() > 0);
    assert!(observed.topology().max_shared_memory_byte_count() > 0);
    assert!(
        observed
            .target_observation()
            .is_some_and(|name| name.starts_with("gfx"))
    );
    assert_data_types(&observed, [true, true], [true, true]);
    Ok(())
}

fn assert_data_types(
    observed: &super::CubeClCapabilitySnapshot,
    expected_presence: [bool; 2],
    expected_runtime_registration: [bool; 2],
) {
    let rows = observed.data_type_capabilities();
    assert_eq!(
        rows.map(|row| row.data_type()),
        [ElementDataType::BFloat16, ElementDataType::Binary32,]
    );
    assert_eq!(
        rows.map(|row| row.type_present()),
        expected_presence.map(kamerton_contracts::v1::CapabilityAnswer::Proven)
    );
    assert_eq!(
        rows.map(|row| row.runtime_type_registered()),
        expected_runtime_registration
    );
    assert!(rows.iter().all(
        |row| row.library_accelerated() == kamerton_contracts::v1::CapabilityAnswer::NotClaimed
    ));
    assert!(
        rows.iter()
            .all(|row| row.native_matrix_core_on_this_device()
                == kamerton_contracts::v1::CapabilityAnswer::NotClaimed)
    );
    assert!(!observed.vector_instruction_route_present());
    assert!(observed.software_managed_shared_memory_route_present());
}
