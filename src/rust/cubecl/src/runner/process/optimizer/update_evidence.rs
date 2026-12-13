//! PROTOCOL-001 `update_evidence`: the before and after state of one optimizer update.
//!
//! Each side binds the content identities of its actual parameters, state TensorPack, descriptor
//! and ledger artifacts, its freshness generation (authenticated or produced, never recomputed
//! from bytes) and the canonical decimal of the actual UINT64 update-count state tensor.

use kamerton_contracts::v1::{ArtifactReference, ElementDataType, ProtocolJsonValue};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TENSOR_RECORD_HEADER_BYTE_COUNT, TensorName, TensorPackResourceBudget, read_tensorpack_record,
};

use super::operation_failure::OperationFailure;
use super::snapshot_json::{content, object, string};

const UPDATE_COUNT: &str = "optimizer_state.update_count";

/// One side of the update: parameters, state TensorPack, descriptor and ledger in that order.
pub(super) struct StateSide<'a> {
    pub(super) artifacts: [&'a ArtifactReference; 4],
    pub(super) generation: &'a str,
    pub(super) update_count: u64,
}

/// Projects the closed update-evidence object.
pub(super) fn project(
    before: &StateSide<'_>,
    after: &StateSide<'_>,
    freeze_selection: &ArtifactReference,
) -> ProtocolJsonValue {
    object(vec![
        ("before", side(before)),
        ("after", side(after)),
        (
            "freeze_selection_artifact_identity",
            content(freeze_selection),
        ),
    ])
}

fn side(state: &StateSide<'_>) -> ProtocolJsonValue {
    let [parameters, tensorpack, descriptor, ledger] = state.artifacts;
    object(vec![
        ("parameters", content(parameters)),
        ("optimizer_state_tensorpack", content(tensorpack)),
        ("optimizer_state", content(descriptor)),
        ("neuron_reset_ledger", content(ledger)),
        ("parameter_generation_id", string(state.generation)),
        ("update_count", string(state.update_count)),
    ])
}

/// Reads the actual UINT64 update count from one complete optimizer-state TensorPack.
pub(super) fn update_count(tensorpack: &[u8]) -> Result<u64, OperationFailure> {
    update_count_with_sha256(tensorpack, &sha256_hex(tensorpack))
}

/// Reads the actual UINT64 update count after authenticating `tensorpack` against `expected_sha256`
/// without allocating all tensor payloads in memory.
pub(super) fn update_count_with_sha256(
    tensorpack: &[u8],
    expected_sha256: &str,
) -> Result<u64, OperationFailure> {
    let extent = tensorpack.len() as u64;
    let count =
        u32::try_from(tensorpack.len() / TENSOR_RECORD_HEADER_BYTE_COUNT).unwrap_or(u32::MAX);
    let name = TensorName::parse(UPDATE_COUNT).map_err(OperationFailure::io)?;
    let record = read_tensorpack_record(
        tensorpack,
        &name,
        expected_sha256,
        TensorPackResourceBudget::new(extent, count, extent),
    )
    .map_err(|_| OperationFailure::io("optimizer state carries no scalar update count"))?;
    if record.data_type() != ElementDataType::Unsigned64 || !record.dimensions().is_empty() {
        return Err(OperationFailure::io(
            "optimizer state carries no scalar update count",
        ));
    }
    let bytes: [u8; 8] = record
        .payload()
        .try_into()
        .map_err(|_| OperationFailure::io("update count is not one UINT64"))?;
    Ok(u64::from_le_bytes(bytes))
}

/// Returns the configuration digest a source descriptor preserves as provenance.
pub(super) fn descriptor_configuration(descriptor: &[u8]) -> Result<String, OperationFailure> {
    descriptor_member(descriptor, "configuration_sha256")
}

/// Returns one top-level string member of an authenticated optimizer descriptor.
pub(super) fn descriptor_member(descriptor: &[u8], name: &str) -> Result<String, OperationFailure> {
    let value = super::json_parser::parse_json(descriptor)
        .map_err(|_| OperationFailure::io("optimizer descriptor is not JSON"))?;
    match value
        .object_members()
        .and_then(|members| members.iter().find(|(member, _)| member.as_ref() == name))
    {
        Some((_, ProtocolJsonValue::String(text))) => Ok(text.to_string()),
        _ => Err(OperationFailure::io(
            "optimizer descriptor lacks a required string member",
        )),
    }
}

/// The closed report provenance of one successful optimizer update and its snapshots.
pub(super) fn provenance(
    snapshots: Vec<ProtocolJsonValue>,
    update_evidence: ProtocolJsonValue,
    source_configuration_sha256: &str,
) -> ProtocolJsonValue {
    train_provenance(
        (snapshots, Vec::new()),
        update_evidence,
        source_configuration_sha256,
    )
}

/// The closed report provenance of a successful update sequence with its train-step records.
pub(super) fn train_provenance(
    (snapshots, train_steps): (Vec<ProtocolJsonValue>, Vec<ProtocolJsonValue>),
    update_evidence: ProtocolJsonValue,
    source_configuration_sha256: &str,
) -> ProtocolJsonValue {
    object(vec![
        ("snapshots", ProtocolJsonValue::Array(snapshots.into())),
        ("train_steps", ProtocolJsonValue::Array(train_steps.into())),
        ("selftest", ProtocolJsonValue::Null),
        ("update_evidence", update_evidence),
        (
            "source_state_configuration_sha256",
            string(source_configuration_sha256),
        ),
    ])
}
