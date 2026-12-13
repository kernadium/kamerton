//! Request fixtures the CubeCL process tests share: the requested HIP execution, admitted
//! configurations, role contracts, forward requests whose inputs are never on disk, and one text
//! edit that breaks a single binding of a document.

use std::error::Error;

use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, LossIdentity, WorkloadConfiguration,
    serialize_configuration,
};
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineReport, EngineReportValues,
    EngineRequest, EngineRequestValues, OutputDeclaration, ProtocolJsonValue,
    SnapshotProducerValues, canonicalize_protocol_json, locked_rust_toolchain,
    project_snapshot_producer, serialize_report,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::request_roles::forward_sequence::CONTROL_ROLE;

/// A well-formed SHA-256 digest that names no real artifact.
pub(super) const DIGEST: &str = "1111111111111111111111111111111111111111111111111111111111111111";
/// The requested execution of the build-owned CubeCL HIP binary32 route.
pub(super) const EXECUTION: &str = r#"{"accumulation_dtype":"fp32","backend_id":"cubecl_hip","compute_dtype":"fp32","configuration_id":"rust_cubecl_cubecl_hip_fp32","device_id":"hip_device_0","engine_id":"rust_cubecl","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_cubecl","storage_dtype":"fp32","target_id":"hip"}"#;
/// An admitted AdamW32 optimizer configuration; its numbers are 0.9, 0.999, 0.01, 1e-8 and 0.1
/// rounded to binary32.
pub(super) const OPTIMIZER: &str = r#"{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612}"#;
/// A one-example mean-squared-error workload.
pub(super) const WORKLOAD: &str = r#"{"batch_size":1,"loss_identity":"mean_squared_error"}"#;
/// The contract and media type of a TensorPack role.
pub(super) const TENSORPACK: (&str, &str) = (
    "kamerton:tensorpack:1.0",
    "application/vnd.kamerton.tensorpack.v1",
);
/// The contract and media type of an engine-protocol JSON role.
pub(super) const PROTOCOL: (&str, &str) = ("kamerton:engine_protocol:1.0", "application/json");
/// The contract and media type of an optimizer-state JSON role.
pub(super) const STATE: (&str, &str) = ("kamerton:optimizer_state:1.0", "application/json");

/// A one-block minimal model configuration shared by closed request-admission fixtures.
pub(super) const SINGLE_BLOCK_MODEL: &str = r#"{"block_count":1,"input_width":1,"intermediate_width":1,"model_width":1,"output_bias":true,"output_width":1,"rms_epsilon":9.999999974752427e-7}"#;

/// Request envelope parameters for closed verb-admission JSON fixtures.
pub(super) struct RequestFixture<'a> {
    pub(super) verb: &'a str,
    pub(super) request_id: &'a str,
    pub(super) model: &'a str,
    pub(super) optimizer: &'a str,
    pub(super) workload: &'a str,
}

/// Exact canonical single-record TensorPack byte count for `SINGLE_BLOCK_MODEL` + `WORKLOAD`
/// (`batch_size=1, input_width=1, output_width=1, mean_squared_error`).
pub(super) fn single_block_step_extent(is_input: bool) -> usize {
    let name_len = if is_input {
        "input".len()
    } else {
        "target".len()
    };
    let header = kamerton_tensorpack::FILE_HEADER_BYTE_COUNT
        + kamerton_tensorpack::TENSOR_RECORD_HEADER_BYTE_COUNT
        + 2 * size_of::<u64>()
        + name_len;
    let align = usize::try_from(kamerton_tensorpack::PAYLOAD_ALIGNMENT_BYTE_COUNT)
        .unwrap_or_else(|_| unreachable!("alignment fits usize"));
    header.next_multiple_of(align) + size_of::<f32>()
}

/// Builds one closed-envelope JSON request string with the declared input and output roles.
pub(super) fn build_request<S: AsRef<str>>(
    fixture: RequestFixture<'_>,
    inputs: &[(S, (&str, &str))],
    outputs: &[(S, (&str, &str))],
) -> String {
    let inputs = inputs
        .iter()
        .map(|(role, (contract, media))| {
            let role = role.as_ref();
            let byte_count = match kamerton_contracts::v1::train_step_role(role) {
                Some((_, is_input)) => single_block_step_extent(is_input),
                None => 8,
            };
            format!(r#"{{"byte_count":"{byte_count}","contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"{role}.bin","sha256":"{DIGEST}"}}"#)
        })
        .collect::<Vec<_>>()
        .join(",");
    let outputs = outputs
        .iter()
        .map(|(role, (contract, media))| {
            let role = role.as_ref();
            format!(r#"{{"contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"outputs/{role}.bin"}}"#)
        })
        .collect::<Vec<_>>()
        .join(",");
    let RequestFixture {
        verb,
        request_id,
        model,
        optimizer,
        workload,
    } = fixture;
    format!(
        r#"{{"allow_substitution":false,"configuration":{{"contract_id":"kamerton:configuration:1.0","execution_configuration":{EXECUTION},"model_configuration":{model},"optimizer_configuration":{optimizer},"workload_configuration":{workload}}},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{outputs}],"inputs":[{inputs}],"output_directory":"outputs","request_id":"{request_id}","requested_execution":{EXECUTION},"verb":"{verb}"}}"#
    )
}

/// Returns `text` with the last occurrence of `from` replaced by `to`.
pub(super) fn replace_last(text: &str, from: &str, to: &str) -> String {
    text.rfind(from).map_or_else(
        || text.to_owned(),
        |at| format!("{}{to}{}", &text[..at], &text[at + from.len()..]),
    )
}

/// A forward request over the small binary32 test configuration whose inputs name files that do
/// not exist, so any attempt to read one fails.
///
/// `inputs` are the declared input roles in order: each is a TensorPack, except the sequence
/// control, which declares the bytes `control`. `outputs` are the declared TensorPack outputs, and
/// `loss` configures mean squared error.
pub(super) fn forward_request(
    inputs: &[&str],
    outputs: &[&str],
    loss: bool,
    control: &[u8],
) -> Result<EngineRequest, Box<dyn Error>> {
    let fixture = crate::engine::test_support::configuration(2, 2, 2, 1, 2, true)?;
    let record = ConfigurationRecord::new(
        *fixture.model_configuration(),
        None,
        fixture.execution_configuration().clone(),
        Some(WorkloadConfiguration::new(
            1,
            loss.then_some(LossIdentity::MeanSquaredError),
        )?),
    );
    let configuration = String::from_utf8(serialize_configuration(&record)?)?;
    let execution = fixture.execution_configuration().to_protocol_execution();
    let execution = String::from_utf8(canonicalize_protocol_json(&execution.to_protocol_json())?)?;
    let inputs = inputs
        .iter()
        .enumerate()
        .map(|(ordinal, role)| missing_input(ordinal, role, control))
        .collect::<Vec<_>>()
        .join(",");
    let outputs = outputs
        .iter()
        .copied()
        .map(declared_output)
        .collect::<Vec<_>>()
        .join(",");
    let (protocol, _) = PROTOCOL;
    let text = format!(
        r#"{{"allow_substitution":false,"configuration":{configuration},"contract_id":"{protocol}","expected_outputs":[{outputs}],"inputs":[{inputs}],"output_directory":"out","request_id":"forward-1","requested_execution":{execution},"verb":"forward"}}"#
    );
    Ok(super::parse_request(text.as_bytes())?)
}

/// One declared input role at the missing path `missing-<ordinal>`; a TensorPack declares
/// placeholder bytes of its own.
fn missing_input(ordinal: usize, role: &str, control: &[u8]) -> String {
    let placeholder = ordinal.to_le_bytes();
    let ((contract, media), bytes) = if role == CONTROL_ROLE {
        (PROTOCOL, control)
    } else {
        (TENSORPACK, placeholder.as_slice())
    };
    let byte_count = bytes.len();
    let digest = sha256_hex(bytes);
    format!(
        r#"{{"byte_count":"{byte_count}","contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"missing-{ordinal}","sha256":"{digest}"}}"#
    )
}

/// One declared TensorPack output role under the output directory `out`.
fn declared_output(role: &str) -> String {
    let (contract, media) = TENSORPACK;
    format!(
        r#"{{"contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"out/{role}.tpk"}}"#
    )
}

/// Admits a minimal HIP fp32 configuration whose execution matches [`EXECUTION`].
pub(super) fn hip_configuration(
    with_optimizer: bool,
    with_workload: bool,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let opt = if with_optimizer { OPTIMIZER } else { "null" };
    let work = if with_workload { WORKLOAD } else { "null" };
    let text = format!(
        r#"{{"contract_id":"kamerton:configuration:1.0","execution_configuration":{EXECUTION},"model_configuration":{SINGLE_BLOCK_MODEL},"optimizer_configuration":{opt},"workload_configuration":{work}}}"#
    );
    let bytes = text.as_bytes();
    Ok(AdmittedConfiguration::admit(
        bytes,
        bytes.len() as u64,
        &sha256_hex(bytes),
    )?)
}

/// Builds a closed `rust_cubecl` HIP producer metadata object accepted by `snapshot_producer::validate`.
pub(super) fn hip_producer_identity(
    executable_sha256: &str,
) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    const LOCK: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.lock"));
    const HIP_PACKAGES: [&str; 7] = [
        "cubecl",
        "cubecl-hip",
        "cubecl-hip-sys",
        "cubecl-cpp",
        "cubecl-llvm",
        "llvm-sys",
        "tracel-llvm-bundler",
    ];
    let toolchain =
        locked_rust_toolchain(LOCK, env!("KAMERTON_RUST_COMPILER_VERSION"), &HIP_PACKAGES)?;
    let implementation = super::snapshot_json::object(vec![
        ("projection_id", super::snapshot_json::string("rust")),
        ("family_id", super::snapshot_json::string("rust_cubecl")),
        ("engine_id", super::snapshot_json::string("rust_cubecl")),
        ("registered", ProtocolJsonValue::Boolean(true)),
    ]);
    Ok(project_snapshot_producer(SnapshotProducerValues {
        implementation,
        commit: Some(&"a".repeat(40)),
        tree: &"b".repeat(40),
        roots: &["src/rust/cubecl/Cargo.toml"],
        toolchain,
        lock_sha256: &sha256_hex(LOCK),
        executable: "kamerton-engine-rust_cubecl",
        executable_sha256,
    }))
}

/// Builds one content-addressed input/output artifact reference for host lineage tests.
pub(super) fn artifact_ref(
    role: &str,
    (contract, media): (&str, &str),
    bytes: &[u8],
) -> ArtifactReference {
    ArtifactReference::new(
        role.into(),
        contract.into(),
        media.into(),
        format!("{role}.bin").into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}

/// Builds an in-memory `EngineRequest` bound to `EXECUTION` and `configuration`.
pub(super) fn envelope_request(
    verb: &str,
    configuration: &AdmittedConfiguration,
    inputs: Vec<ArtifactReference>,
    outputs: &[(&str, (&str, &str))],
) -> Result<EngineRequest, Box<dyn Error>> {
    let execution = super::request_schema::parse_execution(super::json_parser::parse_json(
        EXECUTION.as_bytes(),
    )?)?;
    let expected_outputs: Vec<_> = outputs
        .iter()
        .map(|(role, (contract, media))| {
            OutputDeclaration::new(
                (*role).into(),
                (*contract).into(),
                (*media).into(),
                format!("out/{role}.bin").into(),
            )
        })
        .collect();
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: format!("{verb}-test-1").into(),
        verb: verb.into(),
        output_directory: "out".into(),
        requested_execution: execution,
        allow_substitution: false,
        configuration: super::json_parser::parse_json(&configuration.serialize()?)?,
        inputs: inputs.into(),
        expected_outputs: expected_outputs.into(),
    }))
}

/// Serializes one canonical successful HIP producer report with the given inputs, outputs, and provenance.
pub(super) fn producer_report_bytes(
    verb: &str,
    inputs: Vec<ArtifactReference>,
    outputs: Vec<ArtifactReference>,
    provenance: ProtocolJsonValue,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let execution = super::request_schema::parse_execution(super::json_parser::parse_json(
        EXECUTION.as_bytes(),
    )?)?;
    let report = EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: format!("{verb}-prod-1").into(),
        request_sha256: DIGEST.into(),
        verb: verb.into(),
        status: "success".into(),
        exit_code: 0,
        requested_execution: execution.clone(),
        resolved_execution: execution,
        inputs: inputs.into(),
        outputs: outputs.into(),
        refusal: None,
        error: None,
        capabilities: None,
        provenance,
    });
    Ok(serialize_report(&report)?)
}
