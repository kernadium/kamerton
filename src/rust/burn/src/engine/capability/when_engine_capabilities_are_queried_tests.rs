//! Behavior tests for rust_burn's engine-owned live capability snapshot.

use std::error::Error;

use kamerton_contracts::v1::ElementDataType;

use super::{BurnCapabilityRoute, initialize, query_capabilities};
use crate::engine::when_engine_initialization_is_exercised_tests::configuration;

#[test]
fn should_separate_backend_dtype_support_from_implemented_graph_when_host_is_queried()
-> Result<(), Box<dyn Error>> {
    // Given: one complete model owner on Burn's eager Flex autodiff route.
    let engine = initialize(
        &configuration()?,
        &crate::test_support::initialization_input(0)?,
    )?;
    let generation = engine.parameter_generation_id().clone();

    // When: rust_burn observes the already-selected live backend without executing the graph.
    let observed = query_capabilities(&engine);

    // Then: Burn's actual host facts are reported, while no ROCm graph or acceleration is claimed.
    assert_eq!(observed.route(), BurnCapabilityRoute::HostFlex);
    assert_eq!(observed.route().route_name(), "flex");
    assert!(observed.autodiff_enabled());
    assert_eq!(
        observed.data_type_capabilities().map(|row| row.data_type()),
        [ElementDataType::BFloat16, ElementDataType::Binary32,]
    );
    assert_eq!(
        observed
            .data_type_capabilities()
            .map(|row| row.general_computation_present()),
        // Flex 0.22.0-pre.4 exposes all three types; this is not engine execution admission.
        [true, true]
    );
    assert!(observed.data_type_capabilities().iter().all(|row| {
        !row.complete_graph_path_present()
            && !row.library_matmul_route_used()
            && row.native_matrix_core_route_used().is_none()
    }));
    assert_eq!(engine.parameter_generation_id(), &generation);
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_distinguish_actual_rocm_availability_from_rust_burn_selected_routes()
-> Result<(), Box<dyn Error>> {
    // Given: one complete model owner on rust_burn's selected physical ROCm device.
    let configuration = crate::test_support::with_execution(
        configuration()?,
        &crate::process::test_admitted_execution(),
    )?;
    let engine = super::initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;

    // When: rust_burn observes the live Burn backend and its selected library route.
    let observed = query_capabilities(&engine);

    // Then: the requested BF16 matrix route is not promoted to an executed-ISA attestation;
    // the other dtypes remain without a GPU graph, rather than acquiring admission by availability.
    assert_eq!(observed.route(), BurnCapabilityRoute::Rocm);
    assert_eq!(observed.route().route_name(), "rocm");
    assert!(observed.autodiff_enabled());
    let [bf16, fp32] = *observed.data_type_capabilities();
    assert!(bf16.general_computation_present());
    assert!(bf16.complete_graph_path_present());
    assert!(bf16.library_matmul_route_used());
    assert_eq!(bf16.native_matrix_core_route_used(), None);
    assert!(!fp32.complete_graph_path_present());
    assert!(!fp32.library_matmul_route_used());
    assert_eq!(fp32.native_matrix_core_route_used(), None);
    Ok(())
}
