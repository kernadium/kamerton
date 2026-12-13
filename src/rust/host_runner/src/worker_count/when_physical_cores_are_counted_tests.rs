//! Physical cores are distinct package and core identity pairs among the allowed CPUs.

use super::*;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

/// Four CPUs on one package: CPUs 0 and 2 are the two hardware threads of core 0, and CPUs 1
/// and 3 those of core 1. Each row is (CPU, package, core).
const TWO_CORES_OF_TWO_THREADS: [(u32, u32, u32); 4] = [(0, 0, 0), (1, 0, 1), (2, 0, 0), (3, 0, 1)];

/// A temporary process status file and CPU topology tree, removed when dropped.
struct TopologyFixture {
    root: PathBuf,
}

impl TopologyFixture {
    /// Writes the allowed CPU list and, for each (CPU, package, core) row, its topology files.
    fn new(allowed: &str, topology: &[(u32, u32, u32)]) -> Result<Self, Box<dyn Error>> {
        let root = std::env::temp_dir().join(format!(
            "kamerton-worker-count-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root)?;
        let fixture = Self { root };
        fs::write(
            fixture.root.join("status"),
            format!("Name:\tfixture\nCpus_allowed_list:\t{allowed}\nMems_allowed_list:\t0\n"),
        )?;
        for (cpu, package, core) in topology {
            let directory = fixture
                .root
                .join("cpu")
                .join(format!("cpu{cpu}"))
                .join("topology");
            fs::create_dir_all(&directory)?;
            fs::write(
                directory.join("physical_package_id"),
                format!("{package}\n"),
            )?;
            fs::write(directory.join("core_id"), format!("{core}\n"))?;
        }
        Ok(fixture)
    }

    fn physical_cores(&self) -> Option<usize> {
        allowed_physical_cores(&self.root.join("status"), &self.root.join("cpu"))
            .map(NonZeroUsize::get)
    }
}

impl Drop for TopologyFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[rstest::rstest]
#[case::every_hardware_thread("0-3", 2)]
#[case::one_thread_of_each_core("0-1", 2)]
#[case::both_threads_of_one_core("1,3", 1)]
#[case::a_single_thread("2", 1)]
fn should_count_each_core_once_when_any_of_its_hardware_threads_is_allowed(
    #[case] allowed: &str,
    #[case] expected: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: two cores of two hardware threads each, and an affinity over some of the threads.
    let fixture = TopologyFixture::new(allowed, &TWO_CORES_OF_TWO_THREADS)?;

    // When: the physical cores of the allowed CPUs are counted.
    let observed = fixture.physical_cores();

    // Then: every core with an allowed thread counts once.
    assert_eq!(observed, Some(expected));
    Ok(())
}

#[test]
fn should_count_equal_core_identities_apart_when_they_sit_in_different_packages()
-> Result<(), Box<dyn Error>> {
    // Given: two packages whose cores reuse the same core identities.
    let fixture = TopologyFixture::new("0-3", &[(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)])?;

    // When: the physical cores of the allowed CPUs are counted.
    let observed = fixture.physical_cores();

    // Then: a core is its package and core identity together.
    assert_eq!(observed, Some(4));
    Ok(())
}

#[rstest::rstest]
#[case::an_allowed_cpu_without_topology("0-4")]
#[case::an_empty_list("")]
#[case::a_reversed_range("3-0")]
#[case::a_word("zero")]
fn should_have_no_count_when_the_affinity_or_a_topology_cannot_be_read(
    #[case] allowed: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the same four CPUs, and an affinity that is malformed or names a CPU with no topology.
    let fixture = TopologyFixture::new(allowed, &TWO_CORES_OF_TWO_THREADS)?;

    // When: the physical cores of the allowed CPUs are counted.
    let observed = fixture.physical_cores();

    // Then: there is no count, so the worker count falls back to the available parallelism.
    assert_eq!(observed, None);
    Ok(())
}

#[test]
fn should_stay_within_the_available_parallelism_when_this_process_counts_its_workers()
-> Result<(), Box<dyn Error>> {
    // Given: this test process with its own affinity and any container CPU quota.
    let available = std::thread::available_parallelism()?;

    // When: it counts the workers an engine would start.
    let workers = physical_core_workers()?;

    // Then: it never exceeds the available parallelism.
    assert!(workers <= available);
    Ok(())
}
