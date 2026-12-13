//! Burn-owned retained case semantics; byte identity stays in the shared CAS reader.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::ProtocolJsonValue;
pub(super) use kamerton_host_runner::selftest::artifacts::{
    RetainedArtifact, artifact, binary32_values as binary32, records_with_digest as records,
    require_inventory,
};
use kamerton_host_runner::selftest::artifacts::{rebind_execution_configuration, single_tensor};
use kamerton_tensorpack::TensorRecord;

use super::selftest_fixture::FixtureInventory;

pub(super) fn load_artifact(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    role: &str,
) -> Result<RetainedArtifact, String> {
    RetainedArtifact::load_for_document(&inventory.document, manifest, role)
}

pub(super) fn configuration(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
) -> Result<AdmittedConfiguration, String> {
    if !super::execution::offered(&inventory.execution) {
        return Err("Burn retained case numeric mode or actual offering differs".into());
    }
    rebind_execution_configuration(&inventory.document, manifest, &inventory.execution)
}

pub(super) fn tensor(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    role: &str,
) -> Result<TensorRecord, String> {
    single_tensor(&inventory.document, manifest, role)
}

pub(super) fn batch_identity(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
) -> Result<String, String> {
    let input = load_artifact(inventory, manifest, "logical_input")?;
    let target = load_artifact(inventory, manifest, "logical_target")?;
    super::batch_identity::contents(
        super::batch_identity::logical_content(&input.reference, "input"),
        super::batch_identity::logical_content(&target.reference, "target"),
    )
    .map_err(|(_, message)| message)
}
