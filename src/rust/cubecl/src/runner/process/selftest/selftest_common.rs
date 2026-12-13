//! Actual backend-free product execution for the four governed common rows.

use kamerton_configuration::{AdmittedConfiguration, AuthenticatedInitializationInput};
use kamerton_contracts::v1::CommonSelftestFixture;
use kamerton_host_runner::selftest::common::{CommonExecutionError, execute_row_with};
#[cfg(test)]
use kamerton_host_runner::selftest::common::{compare_observation, execute_with};

use crate::CubeClEngineStateError;

use super::operation_failure::OperationFailure;
use super::selftest_fixture::FixtureInventory;
#[cfg(test)]
use super::selftest_fixture::field;

#[cfg(test)]
#[path = "selftest_common/when_common_operations_are_executed_tests.rs"]
mod when_common_operations_are_executed_tests;

#[cfg(test)]
pub(super) fn execute(inventory: &FixtureInventory) -> Result<(), OperationFailure> {
    let rows = execute_with(
        &inventory.document,
        inventory.artifacts(),
        false,
        materialize_parameters,
    )
    .map_err(map_failure)?;
    for row in &rows {
        compare(inventory, &row.declaration, &row.observed)?;
    }
    Ok(())
}

/// Returns actual product bytes without publishing or stopping a later row on byte mismatch.
pub(super) fn execute_row(
    inventory: &FixtureInventory,
    row: &CommonSelftestFixture,
) -> Result<Vec<u8>, OperationFailure> {
    // CubeCL materializes common initial parameters from the unstripped admitted model section.
    execute_row_with(inventory.artifacts(), row, false, materialize_parameters).map_err(map_failure)
}

fn materialize_parameters(
    configuration: &AdmittedConfiguration,
    seed: &AuthenticatedInitializationInput,
) -> Result<Vec<u8>, CubeClEngineStateError> {
    crate::engine::materialize_initial_parameters(configuration.model_configuration(), seed)
}

#[cfg(test)]
fn compare(
    inventory: &FixtureInventory,
    row: &CommonSelftestFixture,
    observed: &[u8],
) -> Result<(), OperationFailure> {
    let expected = inventory.bytes(row.expected_sha256())?;
    compare_observation(row.fixture_id(), expected, observed, row.expected_sha256())
        .map_err(map_failure)
}

fn map_failure(error: CommonExecutionError<CubeClEngineStateError>) -> OperationFailure {
    match error {
        CommonExecutionError::Io(message) => OperationFailure::io(message),
        CommonExecutionError::Failed(message) => OperationFailure::failed(message),
        CommonExecutionError::Engine(engine_error) => OperationFailure::from(engine_error),
    }
}
