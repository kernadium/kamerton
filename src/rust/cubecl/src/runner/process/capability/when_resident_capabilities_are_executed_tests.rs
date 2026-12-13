//! Host-only probes never assert that an unqueried HIP route is available.

use super::*;
use std::error::Error;

#[cfg(not(feature = "hip"))]
#[test]
fn should_observe_the_actual_empty_build_offering_without_querying_a_gpu()
-> Result<(), Box<dyn Error>> {
    // Given: no HIP runtime is compiled into this engine.
    // When: the actual production observer executes.
    let observed = observe().map_err(|error| error.message)?;
    // Then: it invents neither a CPU offering nor a GPU success row.
    assert!(observed.rows().is_empty());
    Ok(())
}

#[test]
fn should_execute_the_actual_probe_cycle_on_the_explicit_cpu_test_device()
-> Result<(), Box<dyn Error>> {
    // Given: an explicitly test-only CPU device and the existing two-wide source fixture.
    let source = crate::engine::test_support::configuration(2, 2, 2, 1, 2, true)?;
    let execution = source.execution_configuration().to_protocol_execution();
    // This input is a numerical test fixture, not a claimed public CPU or HIP capability row.
    let configuration = configuration(&execution).map_err(|error| error.message)?;
    OBSERVED_PRODUCTS.with(|value| value.set(0));
    // When: the same closed probe performs its four normal forwards on two different inputs.
    execute(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), &configuration)
        .map_err(|error| error.message)?;
    // Then: completion is proved by the production owner's native projection conjunction.
    let blocks = u64::try_from(configuration.model_configuration().block_count())?;
    assert_eq!(
        OBSERVED_PRODUCTS.with(std::cell::Cell::get),
        4 * (2 + 3 * blocks)
    );
    Ok(())
}
