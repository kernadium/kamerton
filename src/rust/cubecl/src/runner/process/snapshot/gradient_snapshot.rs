//! Mandatory `gradient_snapshot_v1` and `activation_cache_v1` projection from exact native and
//! artifact identities.
//!
//! Engine-owned input admission delegates the exact record shape to the shared protocol projection.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, ProtocolJsonValue, SnapshotRecordValues,
    project_snapshot_record,
};

use super::graph_tensors::declared;
use super::operation_failure::OperationFailure;
use super::snapshot_inventory;
use super::snapshot_json::{array, content, field};

/// The native and artifact identities one gradient snapshot binds.
pub(super) struct GradientSnapshotBinding<'phase> {
    pub(super) generation: &'phase str,
    pub(super) fingerprint: &'phase str,
    pub(super) payload: &'phase [u8],
    pub(super) artifact: &'phase ArtifactReference,
}

/// Which PROTOCOL-001 allowed tuple one snapshot record carries.
#[derive(Clone, Copy)]
pub(super) enum SnapshotKind {
    /// `gradient_snapshot_v1` of a backward producer.
    Gradient,
    /// `activation_cache_v1` of forward.
    ActivationCache,
    /// Inactive read-only consumer of a supplied backward diagnostic capture.
    DiagnosticCapture,
}

/// The consumed graph inputs one snapshot names.
pub(super) struct SnapshotSources {
    /// The content identities of the exact source input artifacts.
    pub(super) inputs: ProtocolJsonValue,
    /// The supplied target's content identity, or null for an activation cache.
    pub(super) target: ProtocolJsonValue,
}

/// Projects the complete closed snapshot record for one backward phase over the request's own
/// input and target.
pub(super) fn project(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    binding: GradientSnapshotBinding<'_>,
    producer: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let sources = SnapshotSources {
        inputs: array([content(declared(request, "input")?)]),
        target: content(declared(request, "target")?),
    };
    project_record(
        request,
        configuration,
        (SnapshotKind::Gradient, binding, sources),
        producer,
    )
}

/// Projects one closed snapshot record of `kind` over explicit sources.
pub(super) fn project_record(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    (kind, binding, sources): (SnapshotKind, GradientSnapshotBinding<'_>, SnapshotSources),
    producer: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let decisions = kamerton_contracts::v1::consumed_versions::read("rust_cubecl")
        .map_err(OperationFailure::failed)?;
    let (phase, snapshot_type, payload_name, records) = match kind {
        SnapshotKind::Gradient => (
            "backward",
            "gradient_snapshot_v1",
            "gradient_snapshot",
            snapshot_inventory::gradients(binding.payload)?,
        ),
        SnapshotKind::ActivationCache => (
            "forward",
            "activation_cache_v1",
            "activation_cache",
            snapshot_inventory::records(binding.payload)?,
        ),
        SnapshotKind::DiagnosticCapture => (
            "backward",
            "diagnostic_capture_v1",
            "diagnostic_capture",
            snapshot_inventory::records(binding.payload)?,
        ),
    };
    let execution = field(request.configuration(), "execution_configuration")?;
    project_snapshot_record(SnapshotRecordValues {
        versions: decisions,
        configuration_sha256: configuration.configuration_sha256(),
        parameter_inventory_sha256: snapshot_inventory::parameters(
            configuration.model_configuration(),
        )?,
        generation: binding.generation,
        fingerprint: binding.fingerprint,
        inputs: sources.inputs,
        target: sources.target,
        execution,
        producer,
        tuple: (request.verb(), phase, snapshot_type, payload_name),
        artifact: binding.artifact,
        records,
    })
    .map_err(OperationFailure::failed)
}
