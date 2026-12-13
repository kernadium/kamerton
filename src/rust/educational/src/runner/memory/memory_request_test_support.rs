//! Tiny protocol requests and the shared initial training state for the in-memory entry tests.

use super::publication::artifact_publication_typed_test_support::TestDirectory;
use super::{MemoryOutput, MemoryRefusal, execute_in_memory, run_process_with_source};
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, ElementDataType};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::request_roles::train_step_request::{input_role, output_role};
use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack, encode_tensorpack};
use std::{error::Error, ffi::OsString, fs};

pub(super) const SEED: &[u8] = br#"{"parameter_seed":"0x0000000000000123"}"#;
const FREEZE_NOTHING: &[u8] = br#"{"frozen_cohort_ordinals":[]}"#;
const MODEL: &str = r#"{"block_count":2,"input_width":2,"intermediate_width":3,"model_width":2,"output_bias":true,"output_width":2,"rms_epsilon":9.5367431640625e-7}"#;
const OPTIMIZER: &str = r#"{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612}"#;
const WORKLOAD: &str = r#"{"batch_size":2,"loss_identity":"mean_squared_error"}"#;
pub(super) const INIT_OUTPUTS: [&str; 5] = [
    "initial_parameters",
    "initialization_record",
    "initial_optimizer_state_tensorpack",
    "initial_neuron_reset_ledger",
    "initial_optimizer_state",
];
pub(super) const TRAIN_STEP_OUTPUTS: [&str; 7] = [
    "output",
    "backward_output",
    "gradient_snapshot",
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];

/// In-memory init outputs and the tiny batch, shared by the training-route tests.
pub(super) struct InitialState {
    dtype: String,
    init: Vec<MemoryOutput>,
    input: Vec<u8>,
    target: Vec<u8>,
}

impl InitialState {
    pub(super) fn new(dtype: &str) -> Result<Self, Box<dyn Error>> {
        let init = TinyRequest::new(
            dtype,
            "init",
            (true, false),
            &[("initialization_input", SEED)],
        )
        .expecting(&INIT_OUTPUTS)
        .execute_in_memory()?;
        Ok(Self {
            dtype: dtype.to_owned(),
            init,
            input: input_pack(0.25)?,
            target: target_pack()?,
        })
    }

    pub(super) fn parameters(&self) -> Result<&[u8], Box<dyn Error>> {
        bytes_of(&self.init, "initial_parameters")
    }

    /// Runs one graph-only verb on the initial parameters and the batch.
    pub(super) fn graph(
        &self,
        verb: &str,
        outputs: &[&str],
    ) -> Result<Vec<MemoryOutput>, Box<dyn Error>> {
        let inputs = [
            ("parameters", self.parameters()?),
            ("input", self.input.as_slice()),
            ("target", self.target.as_slice()),
        ];
        Ok(TinyRequest::new(&self.dtype, verb, (false, true), &inputs)
            .expecting(outputs)
            .execute_in_memory()?)
    }

    /// Runs one train-step on the complete initial state, freezing nothing.
    pub(super) fn train_step_request(&self) -> Result<TinyRequest, Box<dyn Error>> {
        let mut inputs = vec![("parameters", self.parameters()?)];
        for (role, initial_role) in [
            ("optimizer_state", "initial_optimizer_state"),
            (
                "optimizer_state_tensorpack",
                "initial_optimizer_state_tensorpack",
            ),
            ("neuron_reset_ledger", "initial_neuron_reset_ledger"),
            ("initialization_record", "initialization_record"),
        ] {
            inputs.push((role, bytes_of(&self.init, initial_role)?));
        }
        inputs.extend([
            ("input", self.input.as_slice()),
            ("target", self.target.as_slice()),
            ("freeze_selection", FREEZE_NOTHING),
        ]);
        Ok(
            TinyRequest::new(&self.dtype, "train-step", (true, true), &inputs)
                .expecting(&TRAIN_STEP_OUTPUTS),
        )
    }
    pub(super) fn train_step(&self) -> Result<Vec<MemoryOutput>, Box<dyn Error>> {
        Ok(self.train_step_request()?.execute_in_memory()?)
    }
}

/// Named artifact bytes in declaration order.
pub(super) type NamedBytes = Vec<(String, Vec<u8>)>;

/// One protocol request held as bytes with its supplied inputs, for both routes.
pub(super) struct TinyRequest {
    dtype: String,
    pub(super) verb: String,
    pub(super) configuration: String,
    pub(super) inputs: NamedBytes,
    pub(super) outputs: Vec<(String, &'static str, &'static str)>,
    pub(super) bytes: Vec<u8>,
}

impl TinyRequest {
    /// `parts` selects (optimizer present, workload present) in the configuration.
    pub(super) fn new(
        dtype: &str,
        verb: &str,
        parts: (bool, bool),
        inputs: &[(&str, &[u8])],
    ) -> Self {
        let configuration = format!(
            r#"{{"contract_id":"kamerton:configuration:1.0","execution_configuration":{},"model_configuration":{MODEL},"optimizer_configuration":{},"workload_configuration":{}}}"#,
            execution(dtype),
            if parts.0 { OPTIMIZER } else { "null" },
            if parts.1 { WORKLOAD } else { "null" },
        );
        Self {
            dtype: dtype.to_owned(),
            verb: verb.to_owned(),
            configuration,
            inputs: inputs
                .iter()
                .map(|(name, bytes)| ((*name).to_owned(), bytes.to_vec()))
                .collect(),
            outputs: Vec::new(),
            bytes: Vec::new(),
        }
    }

    pub(super) fn seeded(mut self) -> Self {
        self.inputs = vec![("initialization_input".to_owned(), SEED.to_vec())];
        self
    }

    pub(super) fn expecting(mut self, outputs: &[&str]) -> Self {
        self.outputs = outputs
            .iter()
            .map(|name| {
                let (contract, media) = declared_type(name);
                ((*name).to_owned(), contract, media)
            })
            .collect();
        self.bytes = self.document().into_bytes();
        self
    }

    fn document(&self) -> String {
        let inputs = self
            .inputs
            .iter()
            .map(|(name, bytes)| {
                let (contract, media) = declared_type(name);
                format!(
                    r#"{{"name":"{name}","contract_id":"{contract}","media_type":"{media}","path":"{name}.bin","byte_count":"{}","sha256":"{}"}}"#,
                    bytes.len(),
                    sha256_hex(bytes)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let outputs = self
            .outputs
            .iter()
            .map(|(name, contract, media)| {
                format!(
                    r#"{{"name":"{name}","contract_id":"{contract}","media_type":"{media}","path":"outputs/{name}.bin"}}"#
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"contract_id":"kamerton:engine_protocol:1.0","request_id":"memory-{}","verb":"{}","output_directory":"outputs","requested_execution":{},"allow_substitution":false,"configuration":{},"inputs":[{inputs}],"expected_outputs":[{outputs}]}}"#,
            self.verb,
            self.verb,
            execution(&self.dtype),
            self.configuration
        )
    }

    pub(super) fn execute_in_memory(&self) -> Result<Vec<MemoryOutput>, MemoryRefusal> {
        let bytes = if self.bytes.is_empty() {
            self.document().into_bytes()
        } else {
            self.bytes.clone()
        };
        let inputs = self
            .inputs
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect::<Vec<_>>();
        execute_in_memory(&bytes, &inputs)
    }

    /// Runs the process route and returns every declared output it published, in order.
    pub(super) fn run_process(&self) -> Result<NamedBytes, Box<dyn Error>> {
        let directory = TestDirectory::new()?;
        let code = self.publish_and_run(&directory)?;
        if code != 0 {
            return Err(format!("process route exited {code}").into());
        }
        self.outputs
            .iter()
            .map(|(name, _, _)| {
                let path = directory.path().join(format!("outputs/{name}.bin"));
                Ok((name.clone(), fs::read(path)?))
            })
            .collect()
    }

    pub(super) fn process_exit_code(&self) -> Result<u8, Box<dyn Error>> {
        self.publish_and_run(&TestDirectory::new()?)
    }

    fn publish_and_run(&self, directory: &TestDirectory) -> Result<u8, Box<dyn Error>> {
        for (name, bytes) in &self.inputs {
            fs::write(directory.path().join(format!("{name}.bin")), bytes)?;
        }
        fs::write(directory.path().join("request.json"), &self.bytes)?;
        Ok(run_process_with_source(
            [
                OsString::from(&self.verb),
                "--request".into(),
                directory.path().join("request.json").into_os_string(),
                "--report".into(),
                directory
                    .path()
                    .join("outputs/report.json")
                    .into_os_string(),
            ],
            None,
        ))
    }
}

/// The protocol execution identity of the educational CPU scalar route for one storage dtype.
fn execution(dtype: &str) -> String {
    format!(
        r#"{{"accumulation_dtype":"fp32","backend_id":"cpu_scalar","compute_dtype":"{dtype}","configuration_id":"rust_educational_cpu_scalar_{dtype}","device_id":"host_cpu","engine_id":"rust_educational","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_scalar","storage_dtype":"{dtype}","target_id":"cpu"}}"#
    )
}

/// Contract and media type of one declared role, from the train-step role tables where listed.
fn declared_type(role: &str) -> (&'static str, &'static str) {
    if let Some((contract, media, _)) = input_role(role) {
        return (contract, media);
    }
    if let Some(binding) = output_role(role) {
        return binding;
    }
    match role {
        "initialization_input" => (ENGINE_PROTOCOL_CONTRACT_ID, "application/json"),
        "initialization_record" => (
            crate::configuration::INITIALIZATION_CONTRACT_ID,
            "application/json",
        ),
        "initial_neuron_reset_ledger" | "initial_optimizer_state" => {
            ("kamerton:optimizer_state:1.0", "application/json")
        }
        _ => (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
    }
}

/// A two-example binary32 batch whose first element is `first`; the rest are fixed.
pub(super) fn input_pack(first: f32) -> Result<Vec<u8>, Box<dyn Error>> {
    binary32_pack("input", &[first, -0.5, 1.5, 0.75])
}

pub(super) fn target_pack() -> Result<Vec<u8>, Box<dyn Error>> {
    binary32_pack("target", &[0.125, -0.25, 0.375, 0.5])
}

fn binary32_pack(name: &str, values: &[f32]) -> Result<Vec<u8>, Box<dyn Error>> {
    let payload = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let record = super::forward::forward_tensors::tensor_record(
        name,
        ElementDataType::Binary32,
        vec![2, 2],
        payload,
    )?;
    Ok(encode_tensorpack(vec![record])?)
}

pub(super) fn record_payload(pack: &[u8], name: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let extent = u64::try_from(pack.len())?;
    let records = decode_tensorpack(
        pack,
        &sha256_hex(pack),
        TensorPackResourceBudget::new(extent, u32::try_from(pack.len())?, extent),
    )?;
    let record = records
        .into_iter()
        .find(|record| record.name().as_str() == name)
        .ok_or_else(|| format!("record {name} absent"))?;
    Ok(record.payload().to_vec())
}

pub(super) fn bytes_of<'outputs>(
    outputs: &'outputs [MemoryOutput],
    name: &str,
) -> Result<&'outputs [u8], Box<dyn Error>> {
    outputs
        .iter()
        .find(|output| output.name() == name)
        .map(MemoryOutput::bytes)
        .ok_or_else(|| format!("output {name} absent").into())
}

pub(super) fn names(outputs: &[MemoryOutput]) -> Vec<&str> {
    outputs.iter().map(MemoryOutput::name).collect()
}

pub(super) fn contents(outputs: &[MemoryOutput]) -> NamedBytes {
    outputs
        .iter()
        .map(|output| (output.name().to_owned(), output.bytes().to_vec()))
        .collect()
}
