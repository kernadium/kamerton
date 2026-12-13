//! Real public-native fixtures and filesystem boundary helpers for executable forward tests.

use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_cryptography::sha256_hex;
use kamerton_educational::{
    configuration::{
        AdmittedConfiguration, AuthenticatedInitializationInput, ConfigurationRecord, LossIdentity,
        ModelConfiguration, ModelConfigurationValues, WorkloadConfiguration,
        serialize_configuration,
    },
    data_type::Tensor,
    engine,
    kernels::EducationalExecutionProfile,
};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};
use std::{
    collections::BTreeMap,
    error::Error,
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

static SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub(crate) struct Fixture {
    pub root: PathBuf,
    pub configuration: String,
    pub requested_execution: String,
    pub inputs: BTreeMap<String, Vec<u8>>,
    pub outputs: Vec<String>,
    pub expected_output: Vec<u8>,
    pub expected_loss: Option<Vec<u8>>,
}

impl Fixture {
    pub(crate) fn new(bf16: bool, loss: Option<LossIdentity>) -> Result<Self, Box<dyn Error>> {
        let root = std::env::temp_dir().join(format!(
            "kamerton-rust-forward-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let dtype = if bf16 { "bf16" } else { "fp32" };
        let requested_execution = format!(
            r#"{{"engine_id":"rust_educational","backend_id":"cpu_scalar","provider_id":"project_owned_scalar","configuration_id":"rust_educational_cpu_scalar_{dtype}","target_id":"cpu","device_id":"host_cpu","master_dtype":"fp32","compute_dtype":"{dtype}","accumulation_dtype":"fp32","storage_dtype":"{dtype}","materialization_permission":"forbid"}}"#
        );
        let (owner, parameters) = initialized_parameters(bf16)?;
        let configuration = configuration(bf16, Some(WorkloadConfiguration::new(2, loss)?))?;
        let input = Tensor::new(vec![0.25_f32, -0.5, 1.5, 0.75], TensorShape::new(&[2, 2])?)?;
        let mse = Tensor::new(vec![0.1_f32, -0.2, 0.3, 0.4], TensorShape::new(&[2, 2])?)?;
        let ce = Tensor::new(vec![0_u32, 1], TensorShape::new(&[2])?)?;
        let target = match loss {
            Some(LossIdentity::MeanSquaredError) => {
                Some(engine::GraphTarget::MeanSquaredError(mse.view()?))
            }
            Some(LossIdentity::SoftmaxCrossEntropy) => {
                Some(engine::GraphTarget::SoftmaxCrossEntropy(ce.view()?))
            }
            None => None,
        };
        let profile = if bf16 {
            EducationalExecutionProfile::BFloat16Conformance
        } else {
            EducationalExecutionProfile::Binary32Diagnostic
        };
        let prediction = engine::predict(
            &owner,
            *configuration.workload_configuration().ok_or("workload")?,
            &input.view()?,
            target.as_ref(),
            profile,
        )?;
        let expected_output = prediction_pack(prediction.output()?)?;
        let expected_loss = prediction
            .loss()
            .map(|loss| binary32_pack("loss", &[], loss.values()))
            .transpose()?;
        let mut inputs = BTreeMap::from([
            ("parameters".into(), parameters),
            (
                "input".into(),
                binary32_pack("input", &[2, 2], input.values())?,
            ),
        ]);
        if let Some(loss) = loss {
            inputs.insert("target".into(), target_pack(loss, &mse, &ce)?);
        }
        let outputs = if loss.is_some() {
            vec!["output".into(), "loss".into()]
        } else {
            vec!["output".into()]
        };
        fs::create_dir(&root)?;
        fs::create_dir(root.join("outputs"))?;
        Ok(Self {
            root,
            configuration: String::from_utf8(configuration.serialize()?)?,
            requested_execution,
            inputs,
            outputs,
            expected_output,
            expected_loss,
        })
    }

    pub(crate) fn request(&self) -> String {
        self.request_in_order(false)
    }

    pub(crate) fn request_in_order(&self, reverse_inputs: bool) -> String {
        let mut inputs = self.inputs.iter().collect::<Vec<_>>();
        if reverse_inputs {
            inputs.reverse();
        }
        let inputs = inputs.into_iter().map(|(name, bytes)| {
            let (contract, media) = artifact_type(name);
            format!(r#"{{"name":"{name}","contract_id":"{contract}","media_type":"{media}","path":"{name}.tensorpack","byte_count":"{}","sha256":"{}"}}"#, bytes.len(), sha256_hex(bytes))
        }).collect::<Vec<_>>().join(",");
        let outputs = self.outputs.iter().map(|name| {
            let (contract, media) = artifact_type(name);
            format!(r#"{{"name":"{name}","contract_id":"{contract}","media_type":"{media}","path":"outputs/{name}.tensorpack"}}"#)
        }).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"contract_id":"kamerton:engine_protocol:1.0","request_id":"forward-1","verb":"forward","output_directory":"outputs","requested_execution":{},"allow_substitution":false,"configuration":{},"inputs":[{inputs}],"expected_outputs":[{outputs}]}}"#,
            self.requested_execution, self.configuration
        )
    }

    pub(crate) fn write(&self) -> Result<(), Box<dyn Error>> {
        for (name, bytes) in &self.inputs {
            fs::write(self.root.join(format!("{name}.tensorpack")), bytes)?;
        }
        fs::write(self.root.join("request.json"), self.request())?;
        Ok(())
    }

    pub(crate) fn run(&self) -> Result<Output, Box<dyn Error>> {
        Ok(
            Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_educational"))
                .args(["forward", "--request"])
                .arg(self.root.join("request.json"))
                .arg("--report")
                .arg(self.root.join("outputs/report.json"))
                .output()?,
        )
    }

    pub(crate) fn native_run(&self) -> u8 {
        kamerton_educational::runner::run_process_with_source(
            [
                std::ffi::OsString::from("forward"),
                "--request".into(),
                self.root.join("request.json").into_os_string(),
                "--report".into(),
                self.root.join("outputs/report.json").into_os_string(),
            ],
            None,
        )
    }

    pub(crate) fn report(&self) -> Result<String, Box<dyn Error>> {
        Ok(fs::read_to_string(self.root.join("outputs/report.json"))?)
    }

    pub(crate) fn output_names(&self) -> Result<Vec<String>, Box<dyn Error>> {
        let mut names = fs::read_dir(self.root.join("outputs"))?
            .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
            .collect::<Result<Vec<_>, _>>()?;
        names.sort();
        Ok(names)
    }
}

fn artifact_type(role: &str) -> (&'static str, &'static str) {
    match role {
        "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
        "parameter_state_report"
        | "activation_cache_report"
        | "gradient_snapshot_report"
        | "last_reset_event"
        | "freeze_selection"
        | "reset_selection"
        | "neuron_reset_event"
        | "initialization_input"
        | "forward_sequence_control"
        | "train_sequence_control"
        | "diagnostic_capture_selection" => ("kamerton:engine_protocol:1.0", "application/json"),
        "optimizer_state"
        | "neuron_reset_ledger"
        | "next_optimizer_state"
        | "next_neuron_reset_ledger"
        | "initial_optimizer_state"
        | "initial_neuron_reset_ledger" => ("kamerton:optimizer_state:1.0", "application/json"),
        _ => (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn initialized_parameters(
    bf16: bool,
) -> Result<(engine::InitializedEngine, Vec<u8>), Box<dyn Error>> {
    let initial = configuration(bf16, None)?;
    let source = br#"{"parameter_seed":"0x0000000000000123"}"#;
    let seed =
        AuthenticatedInitializationInput::admit(source, source.len() as u64, &sha256_hex(source))?;
    let owner = engine::initialize(&initial, &seed)?;
    let parameters = engine::dump_state(&owner, initial.model_configuration())?
        .bytes()
        .to_vec();
    Ok((owner, parameters))
}

fn target_pack(
    loss: LossIdentity,
    mse: &Tensor<f32>,
    ce: &Tensor<u32>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    match loss {
        LossIdentity::MeanSquaredError => binary32_pack("target", &[2, 2], mse.values()),
        LossIdentity::SoftmaxCrossEntropy => pack(
            "target",
            ElementDataType::Unsigned32,
            &[2],
            ce.values()
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
    }
}

fn configuration(
    bf16: bool,
    workload: Option<WorkloadConfiguration>,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let execution =
        kamerton_configuration::test_support::educational_execution_configuration(bf16)?;
    let model = ModelConfiguration::new(ModelConfigurationValues {
        input_width: 2,
        model_width: 2,
        intermediate_width: 3,
        block_count: 2,
        output_width: 2,
        output_bias: true,
        rms_epsilon: 1.0e-6,
    })?;
    let bytes =
        serialize_configuration(&ConfigurationRecord::new(model, None, execution, workload))?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

pub(crate) fn binary32_pack(
    name: &str,
    shape: &[u64],
    values: &[f32],
) -> Result<Vec<u8>, Box<dyn Error>> {
    pack(
        name,
        ElementDataType::Binary32,
        shape,
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

pub(crate) fn pack(
    name: &str,
    dtype: ElementDataType,
    shape: &[u64],
    payload: Vec<u8>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse(name)?,
        dtype,
        shape.to_vec(),
        payload,
    )?])?)
}

pub(crate) fn records(bytes: &[u8]) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    Ok(decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(bytes.len() as u64, bytes.len() as u32, bytes.len() as u64),
    )?)
}

fn prediction_pack(view: engine::GraphOutputView<'_>) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut payload = Vec::new();
    let (dtype, shape) = match view {
        engine::GraphOutputView::Binary32(view) => {
            for row in 0..2 {
                for column in 0..2 {
                    payload.extend_from_slice(&view.value_at(&[row, column])?.to_le_bytes());
                }
            }
            (
                ElementDataType::Binary32,
                view.shape().dimensions().to_vec(),
            )
        }
        engine::GraphOutputView::BFloat16(view) => {
            for row in 0..2 {
                for column in 0..2 {
                    payload
                        .extend_from_slice(&view.value_at(&[row, column])?.to_bits().to_le_bytes());
                }
            }
            (
                ElementDataType::BFloat16,
                view.shape().dimensions().to_vec(),
            )
        }
    };
    pack("output", dtype, &shape, payload)
}
