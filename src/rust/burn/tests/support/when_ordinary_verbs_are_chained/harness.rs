//! Minimal request/artifact helpers for ordinary Burn CPU CLI verb-chain tests.

use super::{CPU_EXECUTION, ProcessDirectory};
use kamerton_configuration::{
    ConfigurationRecord, ExecutionConfiguration, ExecutionConfigurationValues,
    INITIALIZATION_CONTRACT_ID, LossIdentity, ModelConfiguration, ModelConfigurationValues,
    NumericDataType, OptimizerConfiguration, OptimizerVariant, WorkloadConfiguration,
    serialize_configuration,
};
use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, ElementDataType, ProtocolJsonValue, canonicalize_protocol_json,
    parse_json,
    snapshot_json::{array, field, object, string},
};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::{error::Error, fs};

pub(super) const INIT_TRAIN_OUT: [&str; 5] = [
    "initialization_record",
    "initial_parameters",
    "initial_optimizer_state",
    "initial_optimizer_state_tensorpack",
    "initial_neuron_reset_ledger",
];
pub(super) const NEXT_STATE: [&str; 4] = [
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];
pub(super) const TRAIN_STEP_OUT: [&str; 7] = [
    "output",
    "backward_output",
    "gradient_snapshot",
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];
pub(super) const RESET_OUT: [&str; 5] = [
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
    "neuron_reset_event",
];

pub(super) struct VerbConfig {
    configuration: ProtocolJsonValue,
    execution: ProtocolJsonValue,
}

pub(super) struct StateTuple {
    pub(super) params: Vec<u8>,
    pub(super) opt_state: Vec<u8>,
    pub(super) opt_pack: Vec<u8>,
    pub(super) ledger: Vec<u8>,
}

impl StateTuple {
    pub(super) fn from_init(dir: &ProcessDirectory) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            params: read_out(dir, "initial_parameters")?,
            opt_state: read_out(dir, "initial_optimizer_state")?,
            opt_pack: read_out(dir, "initial_optimizer_state_tensorpack")?,
            ledger: read_out(dir, "initial_neuron_reset_ledger")?,
        })
    }

    pub(super) fn from_next(dir: &ProcessDirectory) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            params: read_out(dir, "next_parameters")?,
            opt_state: read_out(dir, "next_optimizer_state")?,
            opt_pack: read_out(dir, "next_optimizer_state_tensorpack")?,
            ledger: read_out(dir, "next_neuron_reset_ledger")?,
        })
    }

    pub(super) fn base_inputs<'a>(
        &'a self,
        init_record: &'a [u8],
    ) -> Vec<(&'static str, &'a [u8])> {
        vec![
            ("parameters", &self.params),
            ("optimizer_state", &self.opt_state),
            ("optimizer_state_tensorpack", &self.opt_pack),
            ("neuron_reset_ledger", &self.ledger),
            ("initialization_record", init_record),
        ]
    }
}

pub(super) fn build_config(
    dtype: &str,
    optimizer: Option<OptimizerVariant>,
    loss: Option<LossIdentity>,
) -> Result<VerbConfig, Box<dyn Error>> {
    let data_type = if dtype == "fp32" {
        NumericDataType::Float32
    } else {
        NumericDataType::Bfloat16
    };
    let exec_json = parse_json(CPU_EXECUTION.replace("bf16", dtype).as_bytes())?;
    let exec_cfg = ExecutionConfiguration::new(ExecutionConfigurationValues {
        configuration_id: format!("rust_burn_flex_{dtype}"),
        engine_id: "rust_burn".into(),
        provider_id: "burn".into(),
        backend_id: "burn_flex".into(),
        target_id: "cpu".into(),
        device_id: "cpu_host".into(),
        compute_data_type: data_type,
        storage_data_type: data_type,
        accumulation_data_type: NumericDataType::Float32,
        master_data_type: NumericDataType::Float32,
        materialization_permission: "forbid".into(),
    })?;
    let model = ModelConfiguration::new(ModelConfigurationValues {
        input_width: 2,
        model_width: 2,
        intermediate_width: 3,
        block_count: 1,
        output_width: 2,
        output_bias: false,
        rms_epsilon: 0.25,
    })?;
    let opt_cfg = optimizer
        .map(|variant| OptimizerConfiguration::new(variant, 0.01, 0.9, 0.999, 1.0e-8, 0.1))
        .transpose()?;
    let workload = loss
        .map(|id| WorkloadConfiguration::new(1, Some(id)))
        .transpose()?;
    let record = ConfigurationRecord::new(model, opt_cfg, exec_cfg, workload);
    Ok(VerbConfig {
        configuration: parse_json(&serialize_configuration(&record)?)?,
        execution: exec_json,
    })
}

pub(super) fn run_verb(
    verb: &str,
    cfg: &VerbConfig,
    inputs: &[(&str, &[u8])],
    outputs: &[&str],
    expected_exit: i32,
) -> Result<ProcessDirectory, Box<dyn Error>> {
    let dir = ProcessDirectory::new()?;
    let mut input_refs = Vec::with_capacity(inputs.len());
    for (role, payload) in inputs {
        let filename = format!("in_{role}.dat");
        fs::write(dir.root.join(&filename), payload)?;
        let (contract, media) = role_media(role);
        input_refs.push(object(vec![
            ("byte_count", string(payload.len())),
            ("contract_id", string(contract)),
            ("media_type", string(media)),
            ("name", string(role)),
            ("path", string(filename)),
            ("sha256", string(sha256_hex(payload))),
        ]));
    }
    let output_decls = array(outputs.iter().map(|role| {
        let (contract, media) = role_media(role);
        object(vec![
            ("contract_id", string(contract)),
            ("media_type", string(media)),
            ("name", string(role)),
            ("path", string(format!("out/{role}.dat"))),
        ])
    }));
    let envelope = canonicalize_protocol_json(&object(vec![
        ("allow_substitution", ProtocolJsonValue::Boolean(false)),
        ("configuration", cfg.configuration.clone()),
        ("contract_id", string(ENGINE_PROTOCOL_CONTRACT_ID)),
        ("expected_outputs", output_decls),
        ("inputs", array(input_refs)),
        ("output_directory", string("out")),
        ("request_id", string(format!("chain-{verb}"))),
        ("requested_execution", cfg.execution.clone()),
        ("verb", string(verb)),
    ]))?;
    let result = dir.run_verb(verb, std::str::from_utf8(&envelope)?)?;
    assert_eq!(
        result.status.code(),
        Some(expected_exit),
        "{verb}: {}",
        fs::read_to_string(dir.root.join("out/report.json")).unwrap_or_default()
    );
    assert!(result.stdout.is_empty() && result.stderr.is_empty());
    Ok(dir)
}

fn role_media(role: &str) -> (&'static str, &'static str) {
    if role == "initialization_record" {
        (INITIALIZATION_CONTRACT_ID, "application/json")
    } else if role.ends_with("optimizer_state") || role.ends_with("neuron_reset_ledger") {
        ("kamerton:optimizer_state:1.0", "application/json")
    } else if role.ends_with("_report")
        || role.ends_with("_selection")
        || role.ends_with("_event")
        || role == "initialization_input"
    {
        (ENGINE_PROTOCOL_CONTRACT_ID, "application/json")
    } else {
        (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        )
    }
}

pub(super) fn read_out(dir: &ProcessDirectory, role: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(fs::read(dir.root.join(format!("out/{role}.dat")))?)
}

pub(super) fn report_update_counts(
    dir: &ProcessDirectory,
) -> Result<(String, String), Box<dyn Error>> {
    let report = parse_json(&fs::read(dir.root.join("out/report.json"))?)?;
    let provenance = field(&report, "provenance").ok_or("provenance absent")?;
    let evidence = field(&provenance, "update_evidence").ok_or("update_evidence absent")?;
    let read_side = |side: &str| -> Result<String, Box<dyn Error>> {
        let node = field(&evidence, side).ok_or("update_evidence side absent")?;
        match field(&node, "update_count") {
            Some(ProtocolJsonValue::String(value)) => Ok(value.to_string()),
            other => Err(format!("unexpected {side}.update_count {other:?}").into()),
        }
    };
    Ok((read_side("before")?, read_side("after")?))
}

pub(super) fn seed_bytes() -> &'static [u8] {
    br#"{"parameter_seed":"0x0000000000000123"}"#
}

pub(super) fn f32_tensor(name: &str, values: [f32; 2]) -> Result<Vec<u8>, Box<dyn Error>> {
    let bytes = values.into_iter().flat_map(f32::to_le_bytes).collect();
    Ok(encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        vec![1, 2],
        bytes,
    )?])?)
}

pub(super) fn u32_class_target(class_index: u32) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse("target")?,
        ElementDataType::Unsigned32,
        vec![1],
        class_index.to_le_bytes().to_vec(),
    )?])?)
}
