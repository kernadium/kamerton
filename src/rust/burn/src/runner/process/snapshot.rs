//! rust_burn-owned producer admission and gradient snapshot binding over shared representations.

use super::{graph, parameter_authority::Failure};
use kamerton_configuration::{AdmittedConfiguration, parameter_snapshot_inventory};
use kamerton_contracts::v1::{
    ArtifactReference, ElementDataType, EngineRequest, ProtocolJsonValue, SnapshotProducerValues,
    SnapshotRecordValues,
    consumed_versions::{self, ConsumedVersions},
    locked_rust_toolchain, project_snapshot_producer, project_snapshot_record,
    snapshot_json::{array, content, digest, field, object, string},
};
use kamerton_cryptography::sha256_hex;
use kamerton_runner_support::{SourceContext, producer_identity};
use kamerton_tensorpack::snapshot_record_inventory;

const EXECUTABLE: &str = "kamerton-engine-rust_burn";
const LOCK: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.lock"));
#[cfg(test)]
const ROOTS: [&str; 2] = ["src/rust/burn/Cargo.toml", "src/rust/burn/src/lib.rs"];

mod consumer;
#[cfg(test)]
mod when_cache_producer_is_bound_tests;
pub(super) use consumer::validate_producer;

pub(super) fn producer(
    source: Option<&SourceContext>,
    backend: &str,
) -> Result<ProtocolJsonValue, Failure> {
    let source =
        source.ok_or_else(|| failed("gradient snapshot requires source commit/tree binding"))?;
    let executable = std::env::current_exe().map_err(|error| (4, error.to_string()))?;
    if executable
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| name.trim_end_matches(".exe"))
        != Some(EXECUTABLE)
    {
        return Err(failed(
            "gradient snapshot requires the shipped Burn executable",
        ));
    }
    let binary_sha = producer_identity()
        .map_err(|_| (4, "executed application authentication failed".into()))?;
    let mut packages = packages(backend)?;
    if backend == "burn_rocm" && cfg!(feature = "fusion") {
        packages.push("burn-fusion");
    }
    let toolchain = locked_rust_toolchain(LOCK, env!("KAMERTON_RUST_COMPILER_VERSION"), &packages)
        .map_err(failed)?;
    Ok(project_snapshot_producer(SnapshotProducerValues {
        implementation: implementation(),
        commit: source.commit(),
        tree: source.tree(),
        roots: &source.roots(),
        toolchain,
        lock_sha256: &sha256_hex(LOCK),
        executable: EXECUTABLE,
        executable_sha256: &binary_sha,
    }))
}

fn packages(backend: &str) -> Result<Vec<&'static str>, Failure> {
    Ok(match backend {
        "burn_flex" => vec![
            "burn",
            "burn-autodiff",
            "burn-flex",
            "gemm",
            "gemm-f32",
            "aligned-vec",
            "macerator",
            "rayon",
            "rayon-core",
        ],
        "burn_rocm" => vec![
            "burn",
            "burn-autodiff",
            "burn-cubecl",
            "cubecl",
            "cubecl-hip",
            "cubecl-hip-sys",
            "cubecl-cpp",
            "cubecl-llvm",
            "llvm-sys",
            "tracel-llvm-bundler",
            "cubek",
        ],
        _ => return Err(failed("snapshot producer backend is not a Burn route")),
    })
}

fn implementation() -> ProtocolJsonValue {
    object(vec![
        ("projection_id", string("rust")),
        ("family_id", string("rust_burn")),
        ("engine_id", string("rust_burn")),
        ("registered", ProtocolJsonValue::Boolean(true)),
    ])
}

pub(super) fn gradient(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    identities: (&str, &str),
    payload: &[u8],
    producer: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, Failure> {
    let declaration = request
        .expected_outputs()
        .iter()
        .find(|output| output.name() == "gradient_snapshot")
        .ok_or_else(|| failed("gradient declaration absent"))?;
    let artifact = ArtifactReference::new(
        declaration.name().into(),
        declaration.contract_id().into(),
        declaration.media_type().into(),
        declaration.path().into(),
        payload.len().to_string().into(),
        sha256_hex(payload).into(),
    );
    project_gradient(
        request,
        configuration,
        GradientBinding {
            identities,
            payload,
            artifact: &artifact,
            input: graph::declared(request, "input")?,
            target: graph::declared(request, "target")?,
            verb: request.verb(),
            producer,
        },
    )
}

pub(super) struct GradientBinding<'a> {
    pub(super) identities: (&'a str, &'a str),
    pub(super) payload: &'a [u8],
    pub(super) artifact: &'a ArtifactReference,
    pub(super) input: &'a ArtifactReference,
    pub(super) target: &'a ArtifactReference,
    pub(super) verb: &'a str,
    pub(super) producer: ProtocolJsonValue,
}

pub(super) fn project_gradient(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    binding: GradientBinding<'_>,
) -> Result<ProtocolJsonValue, Failure> {
    let context = record_context(request, configuration)?;
    project_snapshot_record(SnapshotRecordValues {
        versions: context.versions,
        configuration_sha256: configuration.configuration_sha256(),
        parameter_inventory_sha256: context.parameter_inventory_sha256,
        generation: binding.identities.0,
        fingerprint: binding.identities.1,
        inputs: array([content(binding.input)]),
        target: content(binding.target),
        execution: context.execution,
        producer: binding.producer,
        tuple: (
            binding.verb,
            "backward",
            "gradient_snapshot_v1",
            "gradient_snapshot",
        ),
        artifact: binding.artifact,
        records: snapshot_record_inventory(binding.payload, &[ElementDataType::Binary32])
            .map_err(|error| (4, error.to_string()))?,
    })
    .map_err(failed)
}

/// The facts every Burn snapshot record shares: the consumed versions, the configured parameter
/// inventory digest and the requested execution.
struct RecordContext {
    versions: ConsumedVersions,
    parameter_inventory_sha256: String,
    execution: ProtocolJsonValue,
}

/// Reads the shared record facts in the order each projection checks them: the parameter
/// inventory, the requested execution, the consumed versions, then the inventory digest.
fn record_context(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
) -> Result<RecordContext, Failure> {
    let inventory =
        parameter_snapshot_inventory(configuration.model_configuration()).map_err(failed)?;
    let execution = field(request.configuration(), "execution_configuration")
        .ok_or_else(|| failed("execution absent"))?;
    Ok(RecordContext {
        versions: consumed_versions::read("rust_burn").map_err(failed)?,
        parameter_inventory_sha256: digest(&inventory).map_err(failed)?,
        execution,
    })
}

fn failed(error: impl core::fmt::Display) -> Failure {
    (1, error.to_string())
}

pub(super) fn provenance(
    records: impl IntoIterator<Item = ProtocolJsonValue>,
) -> ProtocolJsonValue {
    object(vec![
        ("snapshots", array(records)),
        ("train_steps", array([])),
        ("selftest", ProtocolJsonValue::Null),
        ("update_evidence", ProtocolJsonValue::Null),
        ("source_state_configuration_sha256", ProtocolJsonValue::Null),
    ])
}

pub(super) struct CacheBinding<'a> {
    pub(super) identities: (&'a str, &'a str),
    pub(super) configuration_sha256: &'a str,
    pub(super) payload: &'a [u8],
    pub(super) artifact: &'a ArtifactReference,
    pub(super) input: &'a ArtifactReference,
    pub(super) producer: ProtocolJsonValue,
}

pub(super) fn cache(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    identities: (&str, &str),
    payload: &[u8],
    producer: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, Failure> {
    let output = request
        .expected_outputs()
        .iter()
        .find(|output| output.name() == "activation_cache")
        .ok_or_else(|| failed("activation cache declaration absent"))?;
    let artifact = ArtifactReference::new(
        output.name().into(),
        output.contract_id().into(),
        output.media_type().into(),
        output.path().into(),
        payload.len().to_string().into(),
        sha256_hex(payload).into(),
    );
    project_cache(
        request,
        configuration,
        CacheBinding {
            identities,
            configuration_sha256: configuration.configuration_sha256(),
            payload,
            artifact: &artifact,
            input: graph::declared(request, "input")?,
            producer,
        },
    )
}

pub(super) fn project_cache(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    binding: CacheBinding<'_>,
) -> Result<ProtocolJsonValue, Failure> {
    let context = record_context(request, configuration)?;
    project_snapshot_record(SnapshotRecordValues {
        versions: context.versions,
        configuration_sha256: binding.configuration_sha256,
        parameter_inventory_sha256: context.parameter_inventory_sha256,
        generation: binding.identities.0,
        fingerprint: binding.identities.1,
        inputs: array([content(binding.input)]),
        target: ProtocolJsonValue::Null,
        execution: context.execution,
        producer: binding.producer,
        tuple: (
            "forward",
            "forward",
            "activation_cache_v1",
            "activation_cache",
        ),
        artifact: binding.artifact,
        records: snapshot_record_inventory(
            binding.payload,
            &[
                ElementDataType::Binary32,
                ElementDataType::BFloat16,
                ElementDataType::Unsigned8,
            ],
        )
        .map_err(|reason| (4, reason.to_string()))?,
    })
    .map_err(failed)
}
