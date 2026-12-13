//! Golden graph-phase fixtures that drive rust_cubecl forward and backward exactly as the harness does.
//!
//! Generated configuration copies: canonical_golden_generator_v1, inputs spec/decisions and benchmarks/profiles.
//! Source: the current `v1` suite, case `case1_benign_graph_v1`,
//! fp32 variants `benign_mse_output_bias` and `benign_cross_entropy_biasless`. Each configuration
//! constant is the exact golden artifact, asserted by SHA-256 before use; only its execution
//! section is bound to this engine. Tensor sources are read from the tracked golden object store
//! and authenticated by their golden SHA-256. No tolerance judgment happens here.

use std::{error::Error, fs, io, process::Output};

use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorPackResourceBudget, TensorRecord, decode_tensorpack};

use crate::golden;
use kamerton_configuration::test_support::golden_configuration::{
    BENIGN_CROSS_ENTROPY as CROSS_ENTROPY, BENIGN_CROSS_ENTROPY_BF16 as CROSS_ENTROPY_BF16,
    BENIGN_MSE as MSE, BENIGN_MSE_BF16 as MSE_BF16,
};

use super::process_fixture::{
    BFLOAT16_REQUESTED_EXECUTION, ProcessDirectory, REQUESTED_EXECUTION, output_declaration,
    request_with_execution,
};

pub(crate) const TENSORPACK: (&str, &str) = (
    "kamerton:tensorpack:1.0",
    "application/vnd.kamerton.tensorpack.v1",
);
const PROTOCOL_JSON: (&str, &str) = ("kamerton:engine_protocol:1.0", "application/json");
/// Synthetic, well-formed Git identities; the process only binds what the orchestrator supplies.
pub(crate) const SOURCE_COMMIT: &str = "1111111111111111111111111111111111111111";
pub(crate) const SOURCE_TREE: &str = "2222222222222222222222222222222222222222";

/// Golden identities of one retained golden cell's configuration, sources and engine execution.
pub(crate) struct GoldenGraphCase {
    pub case_id: &'static str,
    execution: &'static str,
    configuration: &'static str,
    roster_id: &'static str,
    numeric_mode: &'static str,
}

pub(crate) const GOLDEN_GRAPH_CASES: [GoldenGraphCase; 2] = [
    GoldenGraphCase {
        case_id: "benign_mse_output_bias",
        execution: REQUESTED_EXECUTION,
        configuration: MSE,
        roster_id: "1a",
        numeric_mode: "fp32",
    },
    GoldenGraphCase {
        case_id: "benign_cross_entropy_biasless",
        execution: REQUESTED_EXECUTION,
        configuration: CROSS_ENTROPY,
        roster_id: "1b",
        numeric_mode: "fp32",
    },
];

/// The mandatory bf16 cells: the same logical fp32 sources, stored once as bf16 by the engine.
pub(crate) const GOLDEN_BF16_GRAPH_CASES: [GoldenGraphCase; 2] = [
    GoldenGraphCase {
        case_id: "benign_mse_output_bias_bf16",
        execution: BFLOAT16_REQUESTED_EXECUTION,
        configuration: MSE_BF16,
        roster_id: "1a",
        numeric_mode: "bf16",
    },
    GoldenGraphCase {
        case_id: "benign_cross_entropy_biasless_bf16",
        execution: BFLOAT16_REQUESTED_EXECUTION,
        configuration: CROSS_ENTROPY_BF16,
        roster_id: "1b",
        numeric_mode: "bf16",
    },
];

/// One private request directory with its configuration, ordered sources and declared outputs.
pub(crate) struct GraphFixture {
    pub directory: ProcessDirectory,
    pub execution: &'static str,
    pub configuration: String,
    pub inputs: Vec<(String, Vec<u8>)>,
    pub outputs: Vec<String>,
    /// Bytes written for one role instead of the declared bytes, to break authentication.
    pub tampered: Option<(String, Vec<u8>)>,
    /// The orchestration source identity given to the process; `None` removes it.
    pub source: Option<(&'static str, &'static str)>,
}

impl GraphFixture {
    /// Returns the exact golden forward request, with the loss when `with_target` is set.
    pub(crate) fn forward(
        case: &GoldenGraphCase,
        with_target: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let mut configuration = bind_execution(case)?;
        let mut outputs = vec!["output".to_owned()];
        if with_target {
            outputs.push("loss".to_owned());
        } else {
            configuration = without_loss(&configuration)?;
        }
        let mut inputs = vec![
            (
                "parameters".to_owned(),
                golden::artifact(case.roster_id, case.numeric_mode, "initial_parameters")?,
            ),
            (
                "input".to_owned(),
                golden::artifact(case.roster_id, case.numeric_mode, "logical_input")?,
            ),
        ];
        if with_target {
            inputs.push((
                "target".to_owned(),
                golden::artifact(case.roster_id, case.numeric_mode, "logical_target")?,
            ));
        }
        Ok(Self {
            directory: ProcessDirectory::new()?,
            execution: case.execution,
            configuration,
            inputs,
            outputs,
            tampered: None,
            source: None,
        })
    }

    /// Returns the exact golden backward request with a synthetic orchestration source identity.
    pub(crate) fn backward(case: &GoldenGraphCase) -> Result<Self, Box<dyn Error>> {
        let mut fixture = Self::forward(case, true)?;
        fixture.outputs = vec!["backward_output".to_owned(), "gradient_snapshot".to_owned()];
        fixture.source = Some((SOURCE_COMMIT, SOURCE_TREE));
        Ok(fixture)
    }

    /// Returns the bytes supplied for `role`.
    pub(crate) fn input(&self, role: &str) -> Result<&[u8], Box<dyn Error>> {
        Ok(self
            .inputs
            .iter()
            .find(|(name, _)| name == role)
            .ok_or("fixture input role is absent")?
            .1
            .as_slice())
    }

    /// Replaces or adds the bytes supplied for `role`.
    pub(crate) fn set_input(&mut self, role: &str, bytes: Vec<u8>) {
        self.inputs.retain(|(name, _)| name != role);
        self.inputs.push((role.to_owned(), bytes));
    }

    /// Writes every source and the complete request, then runs the executable once.
    pub(crate) fn run(&self, verb: &str) -> io::Result<Output> {
        let text = self.prepare_request(verb)?;
        self.directory.run_with_source(verb, &text, self.source)
    }

    /// Exercises the public adapter without a compiled-source argument, after identical staging.
    pub(crate) fn run_unbound(&self, verb: &str) -> io::Result<u8> {
        let text = self.prepare_request(verb)?;
        self.directory.write("request.json", text.as_bytes())?;
        Ok(kamerton_cubecl::run_process_with_source(
            [
                verb.into(),
                "--request".into(),
                self.directory.path("request.json").into_os_string(),
                "--report".into(),
                self.directory.path("outputs/report.json").into_os_string(),
            ],
            None,
        ))
    }

    pub(crate) fn prepare_request(&self, verb: &str) -> io::Result<String> {
        let mut references = Vec::with_capacity(self.inputs.len());
        for (role, bytes) in &self.inputs {
            let path = format!("{role}.source");
            self.directory.write(&path, bytes)?;
            references.push(reference(role, &path, bytes));
        }
        if let Some((role, bytes)) = &self.tampered {
            self.directory.write(&format!("{role}.source"), bytes)?;
        }
        let outputs = self
            .outputs
            .iter()
            .map(|role| {
                let path = format!("outputs/{role}.tensorpack");
                output_declaration(role, TENSORPACK.0, TENSORPACK.1, &path)
            })
            .collect::<Vec<_>>()
            .join(",");
        Ok(request_with_execution(
            verb,
            &self.configuration,
            (&references.join(","), &outputs, "outputs"),
            self.execution,
        ))
    }

    /// Returns the published bytes of output `role`.
    pub(crate) fn output(&self, role: &str) -> io::Result<Vec<u8>> {
        self.directory.read(&format!("outputs/{role}.tensorpack"))
    }

    /// Returns the sorted file names committed below `outputs`.
    pub(crate) fn output_names(&self) -> io::Result<Vec<String>> {
        let mut names = fs::read_dir(self.directory.path("outputs"))?
            .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
            .collect::<io::Result<Vec<_>>>()?;
        names.sort();
        Ok(names)
    }
}

fn reference(role: &str, path: &str, bytes: &[u8]) -> String {
    let json_roles = [
        "parameter_state_report",
        "last_reset_event",
        "diagnostic_capture_selection",
        "forward_sequence_control",
    ];
    let (contract, media) = if json_roles.contains(&role) {
        PROTOCOL_JSON
    } else {
        TENSORPACK
    };
    format!(
        r#"{{"byte_count":"{}","contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"{path}","sha256":"{}"}}"#,
        bytes.len(),
        sha256_hex(bytes)
    )
}

/// Replaces only the flat execution object of the exact golden configuration.
fn bind_execution(case: &GoldenGraphCase) -> Result<String, Box<dyn Error>> {
    if case.configuration.as_bytes()
        != golden::artifact(case.roster_id, case.numeric_mode, "configuration")?
    {
        return Err("golden configuration does not authenticate".into());
    }
    let key = "\"execution_configuration\":";
    let start = case.configuration.find(key).ok_or("execution is absent")?;
    let end = case.configuration[start..]
        .find('}')
        .ok_or("execution is not a flat object")?
        + start
        + 1;
    Ok(case.configuration.replacen(
        &case.configuration[start..end],
        &format!("{key}{}", case.execution),
        1,
    ))
}

fn without_loss(configuration: &str) -> Result<String, Box<dyn Error>> {
    let key = "\"loss_identity\":\"";
    let start = configuration.find(key).ok_or("loss identity is absent")?;
    let end = configuration[start + key.len()..]
        .find('"')
        .ok_or("loss identity is not a string")?
        + start
        + key.len()
        + 1;
    Ok(configuration.replacen(&configuration[start..end], "\"loss_identity\":null", 1))
}

/// Decodes one authenticated TensorPack with a budget equal to its own extent.
pub(crate) fn records(bytes: &[u8]) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    let extent = u64::try_from(bytes.len())?;
    let budget = TensorPackResourceBudget::new(extent, u32::try_from(bytes.len())?, extent);
    Ok(decode_tensorpack(bytes, &sha256_hex(bytes), budget)?)
}

/// Decodes a single-record TensorPack and verifies its exact name, shape, and element dtype.
pub(crate) fn single_tensor_record(
    bytes: &[u8],
    name: &str,
    shape: &[u64],
    dtype: ElementDataType,
) -> Result<TensorRecord, Box<dyn Error>> {
    let mut decoded = records(bytes)?;
    assert_eq!(decoded.len(), 1);
    let record = decoded.pop().ok_or("record is absent")?;
    assert_eq!(record.name().as_str(), name);
    assert_eq!(record.dimensions(), shape);
    assert_eq!(record.data_type(), dtype);
    Ok(record)
}

impl GraphFixture {
    /// Verifies that a graph request exited with usage error 2, reported `message`, and published
    /// only `report.json`.
    pub(crate) fn assert_usage_refusal(
        &self,
        process: &Output,
        case_id: &str,
        message: &str,
    ) -> Result<(), Box<dyn Error>> {
        assert_eq!(process.status.code(), Some(2), "{case_id}");
        let report = self.directory.report()?;
        assert!(report.contains("\"status\":\"usage_or_configuration_error\""));
        assert!(report.contains(message), "{case_id}: {report}");
        assert_eq!(self.output_names()?, ["report.json"], "{case_id}");
        Ok(())
    }
}

/// Returns the exact fp32 bit patterns of one record.
pub(crate) fn bits(record: &TensorRecord) -> Vec<u32> {
    record
        .payload()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}
