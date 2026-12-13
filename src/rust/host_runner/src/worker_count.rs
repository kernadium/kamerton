//! How many worker threads an engine that runs its own threads starts: one per physical core of
//! the CPUs this process may run on.
//!
//! A physical core is one distinct pair of Linux CPU topology identities (`physical_package_id`,
//! `core_id`) among the CPUs of the process's affinity (`Cpus_allowed_list`), the definition the
//! CPU hardware-limits probe uses. The hardware threads of one core share its execution units, so
//! a second worker on the same core adds no arithmetic throughput.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::Path;

#[cfg(test)]
mod when_physical_cores_are_counted_tests;

/// Returns one worker per physical core this process may use, at most the standard library's
/// available parallelism, which also honours container CPU quotas. Where the topology cannot be
/// read (WebAssembly, or a system without `/proc` and `/sys`), returns that parallelism itself.
///
/// # Errors
/// Returns the standard library's error when even the available parallelism is unknown.
pub fn physical_core_workers() -> std::io::Result<NonZeroUsize> {
    let available = std::thread::available_parallelism()?;
    let cores = allowed_physical_cores(
        Path::new("/proc/self/status"),
        Path::new("/sys/devices/system/cpu"),
    );
    Ok(cores.map_or(available, |cores| cores.min(available)))
}

/// Counts the distinct physical cores among the CPUs a status text allows; `None` when the
/// affinity or the topology of any allowed CPU cannot be read.
fn allowed_physical_cores(status: &Path, cpu_root: &Path) -> Option<NonZeroUsize> {
    let status = std::fs::read_to_string(status).ok()?;
    let mut cores = BTreeSet::new();
    for cpu in parse_cpu_list(allowed_cpu_list(&status)?)? {
        let topology = cpu_root.join(format!("cpu{cpu}")).join("topology");
        let package = read_identity(&topology.join("physical_package_id"))?;
        let core = read_identity(&topology.join("core_id"))?;
        cores.insert((package, core));
    }
    NonZeroUsize::new(cores.len())
}

/// The value of the `Cpus_allowed_list` field of a `/proc/<process>/status` text.
fn allowed_cpu_list(status: &str) -> Option<&str> {
    status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .map(str::trim)
}

/// Parses a Linux CPU list such as `0-3,8,10-11`; `None` when it is empty or malformed.
fn parse_cpu_list(text: &str) -> Option<BTreeSet<u32>> {
    let mut cpus = BTreeSet::new();
    for range in text.split(',') {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        let first = first.trim().parse::<u32>().ok()?;
        let last = last.trim().parse::<u32>().ok()?;
        if first > last {
            return None;
        }
        cpus.extend(first..=last);
    }
    (!cpus.is_empty()).then_some(cpus)
}

fn read_identity(path: &Path) -> Option<u32> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}
