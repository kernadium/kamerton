//! Authenticated retained graph sources, with only the requested execution re-bound.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ArtifactReference, ExecutionConfiguration, ProtocolJsonValue};
use kamerton_host_runner::selftest::artifacts::{
    self as shared_artifacts, RetainedArtifact as SharedRetainedArtifact, binary32_values,
    rebind_execution_configuration, records_with_digest, single_tensor,
};
use kamerton_tensorpack::TensorRecord;

use super::operation_failure::OperationFailure;
use super::selftest_fixture::FixtureInventory;

/// One retained leaf after fixed-root CAS identity authentication, not a caller declaration.
pub(super) struct RetainedArtifact {
    pub(super) bytes: Vec<u8>,
    reference: ArtifactReference,
}

impl RetainedArtifact {
    pub(super) fn load(
        inventory: &FixtureInventory,
        manifest: &ProtocolJsonValue,
        role: &str,
    ) -> Result<Self, OperationFailure> {
        let loaded = SharedRetainedArtifact::load_for_document(&inventory.document, manifest, role)
            .map_err(OperationFailure::io)?;
        Ok(Self {
            bytes: loaded.bytes,
            reference: loaded.reference,
        })
    }

    pub(super) fn input(&self) -> super::apply_inputs::Input<'_> {
        super::apply_inputs::Input {
            bytes: &self.bytes,
            reference: &self.reference,
        }
    }

    pub(super) const fn reference(&self) -> &ArtifactReference {
        &self.reference
    }
}

pub(super) fn artifact<'value>(
    manifest: &'value ProtocolJsonValue,
    role: &str,
) -> Result<&'value ProtocolJsonValue, OperationFailure> {
    shared_artifacts::artifact(manifest, role).map_err(OperationFailure::io)
}

pub(super) fn configuration(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    execution: &ExecutionConfiguration,
) -> Result<AdmittedConfiguration, OperationFailure> {
    super::execution_resolution::resolve_execution(execution).map_err(OperationFailure::io)?;
    rebind_execution_configuration(&inventory.document, manifest, execution)
        .map_err(OperationFailure::io)
}

pub(super) fn records(bytes: &[u8], digest: &str) -> Result<Vec<TensorRecord>, OperationFailure> {
    records_with_digest(bytes, digest).map_err(OperationFailure::io)
}

pub(super) fn tensor(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    role: &str,
) -> Result<TensorRecord, OperationFailure> {
    single_tensor(&inventory.document, manifest, role).map_err(OperationFailure::io)
}

pub(super) fn binary32(record: &TensorRecord) -> Result<Vec<f32>, OperationFailure> {
    binary32_values(record).map_err(OperationFailure::io)
}
