//! The pool is sized only for the CPU route, only when the operator named no size.

use std::cell::Cell;

use super::*;

const PHYSICAL_CORES: NonZeroUsize = NonZeroUsize::new(16).unwrap();

#[test]
fn should_use_the_physical_core_count_when_a_cpu_route_is_admitted() {
    for dtype in ["bf16", "fp32"] {
        // Given: an admitted CPU route, no named size and a known core count.
        let execution = super::super::execution::admitted_cpu_execution(dtype);
        // When: the pool size is chosen.
        let size = pool_size(&execution, None, || Some(PHYSICAL_CORES));
        // Then: it is the physical core count.
        assert_eq!(size, Some(PHYSICAL_CORES), "{dtype}");
    }
}

#[test]
fn should_leave_rayon_alone_when_the_rocm_route_is_admitted() {
    // Given: the ROCm route, which never runs on rayon, and a topology read that records being called.
    let execution = super::super::execution::admitted_execution();
    let topology_read = Cell::new(false);
    // When: the pool size is chosen.
    let size = pool_size(&execution, None, || {
        topology_read.set(true);
        Some(PHYSICAL_CORES)
    });
    // Then: no pool is built, and the topology was never read.
    assert_eq!(size, None);
    assert!(!topology_read.get());
}

#[test]
fn should_leave_rayon_alone_when_the_operator_names_a_worker_count() {
    // Given: a CPU route, an explicit worker count in the environment, and a topology read that records being called.
    let execution = super::super::execution::admitted_cpu_execution("bf16");
    let topology_read = Cell::new(false);
    // When: the pool size is chosen.
    let size = pool_size(&execution, Some(OsStr::new("3")), || {
        topology_read.set(true);
        Some(PHYSICAL_CORES)
    });
    // Then: the named count stands, so no pool is built here, and the topology was never read.
    assert_eq!(size, None);
    assert!(!topology_read.get());
}

#[test]
fn should_leave_rayon_alone_when_the_physical_core_count_is_unknown() {
    // Given: a CPU route and no readable topology.
    let execution = super::super::execution::admitted_cpu_execution("fp32");
    // When: the pool size is chosen.
    let size = pool_size(&execution, None, || None);
    // Then: rayon keeps its own default.
    assert_eq!(size, None);
}
