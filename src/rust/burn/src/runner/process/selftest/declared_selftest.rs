//! Build-owned Burn declaration over compiled CPU/GPU routes, never a numerical verdict.

use kamerton_contracts::v1::expand_selftest_roster;

const INVENTORY: &[u8] = kamerton_contracts::v1::SELFTEST_BUILD_INVENTORY;

pub(super) fn build_owned_roster() -> Result<Vec<u8>, String> {
    from_inventory(INVENTORY)
}

fn from_inventory(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let document = read_inventory(bytes)?;
    expand_selftest_roster(&document, &super::execution::offerings())
        .map_err(|error| error.to_string())
}

pub(super) fn selected_roster(
    execution: &kamerton_contracts::v1::ExecutionConfiguration,
) -> Result<Vec<u8>, String> {
    if !super::execution::offered(execution) {
        return Err("Burn selected selftest route is not compiled".into());
    }
    expand_selftest_roster(&inventory()?, std::slice::from_ref(execution))
        .map_err(|error| error.to_string())
}

pub(super) fn inventory() -> Result<kamerton_contracts::v1::ProtocolJsonValue, String> {
    read_inventory(INVENTORY)
}

fn read_inventory(bytes: &[u8]) -> Result<kamerton_contracts::v1::ProtocolJsonValue, String> {
    kamerton_runner_support::read_selftest_inventory(bytes, "rust_burn")
        .map_err(|error| format!("Burn {error}"))
}

#[cfg(test)]
#[path = "declared_selftest/when_build_owned_burn_roster_is_expanded_tests.rs"]
mod when_build_owned_burn_roster_is_expanded_tests;
