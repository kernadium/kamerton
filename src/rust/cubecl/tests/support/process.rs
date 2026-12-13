//! Filesystem fixtures that drive the rust_cubecl executable exactly as the protocol harness does.

use std::{
    error::Error,
    fs, io,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use kamerton_configuration::{AdmittedConfiguration, plan_parameter_shapes};
use kamerton_cryptography::{Sha256, sha256_hex};
use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack};

static DIRECTORY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Returns the same authenticated build-owned source carrier as the tested executable.
pub(crate) fn compiled_source() -> Result<kamerton_runner_support::SourceContext, Box<dyn Error>> {
    kamerton_runner_support::SourceContext::from_embedded(include_bytes!(concat!(
        env!("OUT_DIR"),
        "/source-binding.json"
    )))
    .ok_or_else(|| "test has no authenticated compiled source".into())
}

/// The HIP route's fp32 execution identity.
pub(crate) const REQUESTED_EXECUTION: &str = r#"{"accumulation_dtype":"fp32","backend_id":"cubecl_hip","compute_dtype":"fp32","configuration_id":"rust_cubecl_cubecl_hip_fp32","device_id":"hip_device_0","engine_id":"rust_cubecl","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_cubecl","storage_dtype":"fp32","target_id":"hip"}"#;

/// The HIP route's bf16 execution identity: bf16 activations, fp32 accumulation and master.
pub(crate) const BFLOAT16_REQUESTED_EXECUTION: &str = r#"{"accumulation_dtype":"fp32","backend_id":"cubecl_hip","compute_dtype":"bf16","configuration_id":"rust_cubecl_cubecl_hip_bf16","device_id":"hip_device_0","engine_id":"rust_cubecl","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_cubecl","storage_dtype":"bf16","target_id":"hip"}"#;

const MODEL: &str = r#"{"block_count":2,"input_width":2,"intermediate_width":3,"model_width":2,"output_bias":true,"output_width":2,"rms_epsilon":9.999999974752427e-7}"#;
const TENSORPACK: (&str, &str) = (
    "kamerton:tensorpack:1.0",
    "application/vnd.kamerton.tensorpack.v1",
);
const RECORD: (&str, &str) = ("kamerton:initialization:1.0", "application/json");

/// One private request directory with an `outputs` directory and create-once destinations.
pub(crate) struct ProcessDirectory {
    root: PathBuf,
}

impl ProcessDirectory {
    pub(crate) fn new() -> io::Result<Self> {
        let sequence = DIRECTORY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "kamerton-cubecl-process-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&root)?;
        fs::create_dir(root.join("outputs"))?;
        Ok(Self { root })
    }

    pub(crate) fn path(&self, relative: &str) -> PathBuf {
        self.root.join(relative)
    }

    pub(crate) fn write(&self, relative: &str, bytes: &[u8]) -> io::Result<()> {
        fs::write(self.path(relative), bytes)
    }

    /// Writes `request` and runs the built executable with the exact protocol argument vector.
    pub(crate) fn run(&self, verb: &str, request: &str) -> io::Result<Output> {
        self.run_reporting(verb, request, "outputs/report.json")
    }

    /// Runs like [`Self::run`] with the report at `report` below the request directory.
    pub(crate) fn run_reporting(
        &self,
        verb: &str,
        request: &str,
        report: &str,
    ) -> io::Result<Output> {
        self.write("request.json", request.as_bytes())?;
        self.run_arguments(&[
            verb,
            "--request",
            path_text(&self.path("request.json"))?,
            "--report",
            path_text(&self.path(report))?,
        ])
    }

    pub(crate) fn create_directory(&self, relative: &str) -> io::Result<()> {
        fs::create_dir_all(self.path(relative))
    }

    pub(crate) fn run_arguments(&self, arguments: &[&str]) -> io::Result<Output> {
        Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_cubecl"))
            .args(arguments)
            .current_dir(&self.root)
            .output()
    }

    /// Runs like [`Self::run`] with the orchestration source identity set, or removed when `None`.
    pub(crate) fn run_with_source(
        &self,
        verb: &str,
        request: &str,
        source: Option<(&str, &str)>,
    ) -> io::Result<Output> {
        self.write("request.json", request.as_bytes())?;
        let mut command = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_cubecl"));
        command
            .args([
                verb,
                "--request",
                "request.json",
                "--report",
                "outputs/report.json",
            ])
            .current_dir(&self.root);
        match source {
            Some((commit, tree)) => command
                .env("KAMERTON_SOURCE_COMMIT", commit)
                .env("KAMERTON_SOURCE_TREE", tree),
            None => command
                .env_remove("KAMERTON_SOURCE_COMMIT")
                .env_remove("KAMERTON_SOURCE_TREE"),
        };
        command.output()
    }

    /// Runs like [`Self::run`] with extra environment variables set for this process only.
    #[cfg(feature = "hip")]
    pub(crate) fn run_with_environment(
        &self,
        verb: &str,
        request: &str,
        environment: &[(&str, &str)],
    ) -> io::Result<Output> {
        self.run_in(verb, request, "outputs/report.json", environment)
    }

    /// Writes `request` and runs the executable with relative paths, the report at `report`,
    /// and `environment` set for this process only.
    pub(crate) fn run_in(
        &self,
        verb: &str,
        request: &str,
        report: &str,
        environment: &[(&str, &str)],
    ) -> io::Result<Output> {
        self.write("request.json", request.as_bytes())?;
        Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_cubecl"))
            .args([verb, "--request", "request.json", "--report", report])
            .envs(environment.iter().copied())
            .current_dir(&self.root)
            .output()
    }

    pub(crate) fn read(&self, relative: &str) -> io::Result<Vec<u8>> {
        fs::read(self.path(relative))
    }

    pub(crate) fn report(&self) -> io::Result<String> {
        fs::read_to_string(self.path("outputs/report.json"))
    }

    pub(crate) fn exists(&self, relative: &str) -> bool {
        self.path(relative).exists()
    }
}

impl Drop for ProcessDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn path_text(path: &Path) -> io::Result<&str> {
    path.to_str()
        .ok_or_else(|| io::Error::other("temporary path is not UTF-8"))
}

/// Returns the complete graph-only configuration bound to the host execution identity.
pub(crate) fn graph_only_configuration() -> String {
    configuration("null", "null")
}

/// Returns one complete configuration with explicit optimizer and workload sections.
pub(crate) fn configuration(optimizer: &str, workload: &str) -> String {
    format!(
        r#"{{"contract_id":"kamerton:configuration:1.0","execution_configuration":{REQUESTED_EXECUTION},"model_configuration":{MODEL},"optimizer_configuration":{optimizer},"workload_configuration":{workload}}}"#
    )
}

/// Returns the exact canonical protocol-owned seed record.
pub(crate) fn seed_input(seed: u64) -> Vec<u8> {
    format!("{{\"parameter_seed\":\"0x{seed:016x}\"}}").into_bytes()
}

/// Returns one input artifact reference for bytes written at `path`.
pub(crate) fn input_reference(name: &str, path: &str, bytes: &[u8]) -> String {
    format!(
        r#"{{"byte_count":"{}","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"{name}","path":"{path}","sha256":"{}"}}"#,
        bytes.len(),
        sha256_hex(bytes)
    )
}

/// Returns the declared graph-only init outputs in the given role order.
pub(crate) fn init_outputs(roles: &[&str]) -> String {
    roles
        .iter()
        .map(|role| {
            let (contract, media) = if *role == "initialization_record" {
                RECORD
            } else {
                TENSORPACK
            };
            format!(
                r#"{{"contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"outputs/{role}.bin"}}"#
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Returns one complete request envelope publishing below `outputs`.
pub(crate) fn request(verb: &str, configuration: &str, inputs: &str, outputs: &str) -> String {
    request_in(verb, configuration, inputs, outputs, "outputs")
}

/// Returns one complete request envelope publishing below `output_directory`.
pub(crate) fn request_in(
    verb: &str,
    configuration: &str,
    inputs: &str,
    outputs: &str,
    output_directory: &str,
) -> String {
    request_with_execution(
        verb,
        configuration,
        (inputs, outputs, output_directory),
        REQUESTED_EXECUTION,
    )
}

/// Returns one complete request envelope for an explicit requested execution identity.
pub(crate) fn request_with_execution(
    verb: &str,
    configuration: &str,
    (inputs, outputs, output_directory): (&str, &str, &str),
    execution: &str,
) -> String {
    format!(
        r#"{{"allow_substitution":false,"configuration":{configuration},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{outputs}],"inputs":[{inputs}],"output_directory":"{output_directory}","request_id":"{verb}-1","requested_execution":{execution},"verb":"{verb}"}}"#
    )
}

/// Returns one output declaration.
pub(crate) fn output_declaration(role: &str, contract: &str, media: &str, path: &str) -> String {
    format!(
        r#"{{"contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"{path}"}}"#
    )
}

/// Writes the seed input and returns a complete init request for `configuration`.
pub(crate) fn init_request(
    directory: &ProcessDirectory,
    configuration: &str,
    roles: &[&str],
) -> io::Result<String> {
    let seed = seed_input(0x123);
    directory.write("seed.json", &seed)?;
    Ok(request(
        "init",
        configuration,
        &input_reference("initialization_input", "seed.json", &seed),
        &init_outputs(roles),
    ))
}

/// Admits `configuration` exactly as a native caller would.
pub(crate) fn admitted(configuration: &str) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let bytes = configuration.as_bytes();
    Ok(AdmittedConfiguration::admit(
        bytes,
        u64::try_from(bytes.len())?,
        &sha256_hex(bytes),
    )?)
}

/// Recomputes PROTOCOL-001's parameter fingerprint from TensorPack bytes and the graph order.
///
/// For each parameter in GRAPH-001 generation order: UTF-8 name, NUL, comma-joined shape, NUL,
/// and the exact little-endian binary32 payload, all hashed as one stream.
pub(crate) fn parameter_fingerprint(
    tensorpack: &[u8],
    configuration: &AdmittedConfiguration,
) -> Result<String, Box<dyn Error>> {
    let budget = TensorPackResourceBudget::new(1 << 20, 64, 1 << 20);
    let records = decode_tensorpack(tensorpack, &sha256_hex(tensorpack), budget)?;
    let plan = plan_parameter_shapes(configuration.model_configuration());
    let mut digest = Sha256::new();
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let record = records
            .iter()
            .find(|record| record.name().as_str() == descriptor.canonical_name())
            .ok_or("parameter record is absent")?;
        let shape = descriptor
            .shape()
            .dimensions()
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        digest.update(descriptor.canonical_name().as_bytes());
        digest.update(b"\0");
        digest.update(shape.as_bytes());
        digest.update(b"\0");
        digest.update(record.payload());
    }
    Ok(digest.finalize_hex())
}

/// Returns the lowercase value of one top-level canonical string member.
pub(crate) fn string_member(document: &str, name: &str) -> Option<String> {
    let marker = format!("\"{name}\":\"");
    let start = document.find(&marker)? + marker.len();
    let length = document[start..].find('"')?;
    Some(document[start..start + length].to_owned())
}
