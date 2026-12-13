//! Actual rust_optimized producer facts and existing closed snapshot projection; no qualification claim.

use super::publication::{Members, provenance};
use crate::engine::Engine;
use kamerton_configuration::{AdmittedConfiguration, parameter_snapshot_inventory};
use kamerton_contracts::v1::{
    ArtifactReference, ElementDataType, EngineRequest, ProtocolJsonValue, SnapshotProducerValues,
    SnapshotRecordValues, project_snapshot_producer, project_snapshot_record,
    snapshot_json::{array, content, digest, object, string},
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::operation_error::OperationFailure;
use kamerton_runner_support::{RunnerInvocation, SourceContext};
use kamerton_tensorpack::snapshot_record_inventory;

const EXECUTABLE: &str = "kamerton-engine-rust_optimized";
const LOCK: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.lock"));

pub(super) fn actual(
    source: Option<&SourceContext>,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let source =
        source.ok_or_else(|| OperationFailure::failed("external source commit/tree required"))?;
    let path = std::env::current_exe().map_err(OperationFailure::io)?;
    if path
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| name.trim_end_matches(".exe"))
        != Some(EXECUTABLE)
    {
        return Err(OperationFailure::failed(
            "actual rust_optimized executable required",
        ));
    }
    let toolchain = kamerton_contracts::v1::locked_rust_toolchain(
        LOCK,
        env!("KAMERTON_RUST_COMPILER_VERSION"),
        &[],
    )
    .map_err(OperationFailure::failed)?;
    Ok(project_snapshot_producer(SnapshotProducerValues {
        implementation: object(vec![
            ("projection_id", string("rust")),
            ("family_id", string("rust_optimized")),
            ("engine_id", string("rust_optimized")),
            ("registered", ProtocolJsonValue::Boolean(false)),
        ]),
        commit: source.commit(),
        tree: source.tree(),
        roots: &source.roots(),
        toolchain,
        lock_sha256: &sha256_hex(LOCK),
        executable: EXECUTABLE,
        executable_sha256: &kamerton_runner_support::producer_identity()
            .map_err(|_| OperationFailure::io("executed binary authentication failed"))?,
    }))
}

pub(super) fn outputs(
    request: &EngineRequest,
    members: &Members,
) -> Result<Vec<ArtifactReference>, OperationFailure> {
    kamerton_runner_support::member_references(request, |role| {
        members
            .iter()
            .find(|(name, _)| *name == role)
            .map(|(_, bytes)| bytes.as_slice())
    })
    .map_err(OperationFailure::failed)
}

pub(super) struct Phase<'a> {
    pub(super) generation: &'a str,
    pub(super) fingerprint: &'a str,
    pub(super) input: &'a ArtifactReference,
    pub(super) target: Option<&'a ArtifactReference>,
}

pub(super) fn project(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    phase: Phase<'_>,
    artifact: &ArtifactReference,
    payload: &[u8],
    producer: ProtocolJsonValue,
    cache: bool,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let (verb, stage, kind, role) = if cache {
        (
            "forward",
            "forward",
            "activation_cache_v1",
            "activation_cache",
        )
    } else {
        (
            request.verb(),
            "backward",
            "gradient_snapshot_v1",
            "gradient_snapshot",
        )
    };
    project_snapshot_record(SnapshotRecordValues {
        versions: kamerton_contracts::v1::consumed_versions::read("rust_optimized")
            .map_err(OperationFailure::failed)?,
        configuration_sha256: configuration.configuration_sha256(),
        parameter_inventory_sha256: digest(
            &parameter_snapshot_inventory(configuration.model_configuration())
                .map_err(OperationFailure::failed)?,
        )
        .map_err(OperationFailure::failed)?,
        generation: phase.generation,
        fingerprint: phase.fingerprint,
        inputs: array([content(phase.input)]),
        target: phase.target.map_or(ProtocolJsonValue::Null, content),
        execution: request.requested_execution().to_protocol_json(),
        producer,
        tuple: (verb, stage, kind, role),
        artifact,
        records: snapshot_record_inventory(
            payload,
            &[
                ElementDataType::Binary32,
                ElementDataType::BFloat16,
                ElementDataType::Unsigned8,
            ],
        )
        .map_err(OperationFailure::io)?,
    })
    .map_err(OperationFailure::failed)
}

pub(super) fn attach(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    engine: &Engine,
    members: &Members,
    phase: Phase<'_>,
    cache: bool,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let role = if cache {
        "activation_cache"
    } else {
        "gradient_snapshot"
    };
    let outputs = outputs(request, members)?;
    let artifact = outputs
        .iter()
        .find(|artifact| artifact.name() == role)
        .ok_or_else(|| OperationFailure::failed("snapshot output absent"))?;
    let payload = &members
        .iter()
        .find(|(name, _)| *name == role)
        .ok_or_else(|| OperationFailure::failed("snapshot payload absent"))?
        .1;
    let snapshot = project(
        request,
        engine.configuration(),
        phase,
        artifact,
        payload,
        actual(invocation.source_context())?,
        cache,
    )?;
    let mut value = provenance();
    set(&mut value, "snapshots", array([snapshot]))?;
    Ok(value)
}

pub(super) fn set(
    object: &mut ProtocolJsonValue,
    name: &str,
    value: ProtocolJsonValue,
) -> Result<(), OperationFailure> {
    let ProtocolJsonValue::Object(fields) = object else {
        return Err(OperationFailure::failed("provenance projection absent"));
    };
    let field = fields
        .iter_mut()
        .find(|(candidate, _)| candidate.as_ref() == name)
        .ok_or_else(|| OperationFailure::failed("provenance field absent"))?;
    field.1 = value;
    Ok(())
}
