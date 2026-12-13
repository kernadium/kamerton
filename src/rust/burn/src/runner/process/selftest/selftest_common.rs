//! Actual production primitives and Burn materialization for four exact common observations.
//! No route selection, numerical limit, complete-six-row success or public report shape.

pub(super) use kamerton_host_runner::selftest::common::CommonObservation;
use kamerton_host_runner::selftest::common::execute_with;
#[cfg(test)]
use kamerton_host_runner::selftest::common::require_exact_observations;

use super::selftest_fixture::FixtureInventory;

#[cfg(test)]
#[path = "selftest_common/when_common_operations_are_executed_tests.rs"]
mod when_common_operations_are_executed_tests;

pub(super) fn execute(inventory: &FixtureInventory) -> Result<Vec<CommonObservation>, String> {
    // Burn evaluates common initialization without rewriting workload fields on the admitted case.
    execute_with(
        &inventory.document,
        &inventory.artifacts,
        false,
        crate::engine::materialize_initial_parameters,
    )
    .map_err(|error| error.to_string())
}

#[cfg(test)]
pub(super) fn require_exact(rows: &[CommonObservation]) -> Result<(), String> {
    require_exact_observations(rows, 4)
}
