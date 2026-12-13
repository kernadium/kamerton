//! Shared actual primitive observations with rust_educational-owned initialization dispatch.

use super::selftest_fixture::FixtureInventory;
use crate::configuration::{AdmittedConfiguration, AuthenticatedInitializationInput};
pub(in crate::runner) use kamerton_host_runner::selftest::common::CommonObservation;
#[cfg(test)]
use kamerton_host_runner::selftest::common::require_exact;

pub(in crate::runner) fn execute(
    inventory: &FixtureInventory,
) -> Result<Vec<CommonObservation>, String> {
    kamerton_host_runner::selftest::common::execute(inventory, initialize)
}

fn initialize(
    configuration: &AdmittedConfiguration,
    seed: &AuthenticatedInitializationInput,
) -> Result<Vec<u8>, String> {
    let engine =
        crate::engine::initialize(configuration, seed).map_err(|error| error.to_string())?;
    crate::engine::dump_state(&engine, configuration.model_configuration())
        .map(|state| state.into_parts().0)
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod when_common_operations_are_executed_tests;
