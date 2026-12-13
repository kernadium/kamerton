//! Explicit process scratch and artifact bindings, never retained qualification evidence.
use kamerton_configuration::{
    ConfigurationRecord, ExecutionConfiguration, LossIdentity, ModelConfiguration,
    OptimizerConfiguration, OptimizerVariant, WorkloadConfiguration, serialize_configuration,
};
use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, ElementDataType, ProtocolJsonValue, canonicalize_protocol_json,
    parse_json,
    snapshot_json::{array, object, string},
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::report_value::{field, text};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::{
    error::Error,
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;
pub(crate) type Inputs = Vec<(&'static str, Vec<u8>)>;
pub(crate) const INITIAL: [&str; 5] = [
    "initial_parameters",
    "initialization_record",
    "initial_optimizer_state_tensorpack",
    "initial_neuron_reset_ledger",
    "initial_optimizer_state",
];
pub(crate) const FINAL: [&str; 4] = [
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];
static NEXT: AtomicU64 = AtomicU64::new(0);

pub(crate) struct Fixture {
    root: PathBuf,
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    execution: ExecutionConfiguration,
}

pub(crate) struct Run {
    pub root: PathBuf,
    pub code: Option<i32>,
    pub report: ProtocolJsonValue,
    pub report_bytes: Vec<u8>,
}

impl Fixture {
    pub(crate) fn new(bf16: bool, hybrid: bool) -> Result<Self> {
        let root = std::env::temp_dir().join(format!(
            "kamerton-rust_optimized-process-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root)?;
        let execution = kamerton_optimized::engine::offered_executions()?
            .into_iter()
            .find(|route| {
                (route.compute_data_type() == kamerton_configuration::NumericDataType::Bfloat16)
                    == bf16
            })
            .ok_or("route absent")?;
        Ok(Self {
            root,
            model: kamerton_configuration::test_support::model_configuration(2, 2, 3, 1, 2, true)?,
            optimizer: OptimizerConfiguration::new(
                if hybrid {
                    OptimizerVariant::HybridBlockwiseAdamW8Bit
                } else {
                    OptimizerVariant::AdamW32
                },
                0.01,
                0.9,
                0.999,
                1.0e-8,
                0.1,
            )?,
            execution,
        })
    }

    pub(crate) fn configuration(&self, workload: bool) -> Result<ProtocolJsonValue> {
        let record = ConfigurationRecord::new(
            self.model,
            Some(self.optimizer),
            self.execution.clone(),
            workload
                .then(|| WorkloadConfiguration::new(2, Some(LossIdentity::MeanSquaredError)))
                .transpose()?,
        );
        Ok(parse_json(&serialize_configuration(&record)?)?)
    }

    pub(crate) fn execution(&self) -> ProtocolJsonValue {
        self.execution.to_protocol_execution().to_protocol_json()
    }

    pub(crate) fn prediction_configuration(&self) -> Result<ProtocolJsonValue> {
        let record = ConfigurationRecord::new(
            self.model,
            None,
            self.execution.clone(),
            Some(WorkloadConfiguration::new(2, None)?),
        );
        Ok(parse_json(&serialize_configuration(&record)?)?)
    }

    pub(crate) fn initialize(&self) -> Result<Run> {
        let run = self.run(
            "initial",
            "init",
            self.configuration(false)?,
            vec![(
                "initialization_input",
                br#"{"parameter_seed":"0x0000000000000007"}"#.to_vec(),
            )],
            &INITIAL,
            None,
        )?;
        assert_eq!(run.code, Some(0), "{:?}", run.report);
        Ok(run)
    }

    pub(crate) fn overflowing_parameters(&self) -> Result<Vec<u8>> {
        let original = kamerton_optimized::engine::Parameters::initialize(self.model, 7)?;
        let plan = kamerton_configuration::ParameterShapePlan::new(&self.model);
        let entries =
            original
                .registry()
                .entries()
                .iter()
                .enumerate()
                .map(|(index, entry)| {
                    let values = if index == 0 {
                        vec![2.0; entry.values().len()]
                    } else {
                        entry.values().to_vec()
                    };
                    kamerton_host_parameters::ParameterRegistryEntry::new(
                        plan.descriptor(index as u64)?,
                        values,
                    )
                })
                .collect::<std::result::Result<
                    Vec<_>,
                    kamerton_host_parameters::ParameterInitializationError,
                >>()?;
        Ok(kamerton_optimized::engine::Parameters::from_registry(
            self.model,
            kamerton_host_parameters::ParameterRegistry::new(entries),
        )?
        .dump()?
        .into_parts()
        .0)
    }

    pub(crate) fn run(
        &self,
        label: &str,
        verb: &str,
        configuration: ProtocolJsonValue,
        inputs: Inputs,
        outputs: &[&str],
        execution: Option<(ProtocolJsonValue, bool)>,
    ) -> Result<Run> {
        let root = self.write_request(label, verb, configuration, inputs, outputs, execution)?;
        let output = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_optimized"))
            .args([verb, "--request"])
            .arg(root.join("request.json"))
            .arg("--report")
            .arg(root.join("outputs/report.json"))
            // Deliberately syntactic unit-test identities, not a committed-source attestation.
            .env("KAMERTON_SOURCE_COMMIT", "a".repeat(40))
            .env("KAMERTON_SOURCE_TREE", "b".repeat(40))
            .output()?;
        assert!(
            output.stdout.is_empty() && output.stderr.is_empty(),
            "{output:?}"
        );
        let (report, report_bytes) = read_report(&root, output.status.code())?;
        Ok(Run {
            root,
            code: output.status.code(),
            report,
            report_bytes,
        })
    }

    pub(crate) fn write_request(
        &self,
        label: &str,
        verb: &str,
        configuration: ProtocolJsonValue,
        inputs: Inputs,
        outputs: &[&str],
        execution: Option<(ProtocolJsonValue, bool)>,
    ) -> Result<PathBuf> {
        let root = self.root.join(label);
        fs::create_dir(&root)?;
        fs::create_dir(root.join("outputs"))?;
        let mut references = Vec::new();
        for (name, bytes) in inputs {
            fs::write(root.join(name), &bytes)?;
            let (contract, media) = artifact_type(name);
            references.push(object(vec![
                ("name", string(name)),
                ("contract_id", string(contract)),
                ("media_type", string(media)),
                ("path", string(name)),
                ("byte_count", string(bytes.len().to_string())),
                ("sha256", string(sha256_hex(&bytes))),
            ]));
        }
        let declarations = outputs.iter().map(|name| {
            let (contract, media) = artifact_type(name);
            object(vec![
                ("name", string(*name)),
                ("contract_id", string(contract)),
                ("media_type", string(media)),
                ("path", string(format!("outputs/{name}"))),
            ])
        });
        let (execution, substitute) = execution.unwrap_or_else(|| (self.execution(), false));
        let request = canonicalize_protocol_json(&object(vec![
            ("contract_id", string(ENGINE_PROTOCOL_CONTRACT_ID)),
            ("request_id", string(label)),
            ("verb", string(verb)),
            ("output_directory", string("outputs")),
            ("requested_execution", execution),
            ("allow_substitution", ProtocolJsonValue::Boolean(substitute)),
            ("configuration", configuration),
            ("inputs", array(references)),
            ("expected_outputs", array(declarations)),
        ]))?;
        fs::write(root.join("request.json"), request)?;
        Ok(root)
    }
}

fn read_report(root: &std::path::Path, code: Option<i32>) -> Result<(ProtocolJsonValue, Vec<u8>)> {
    match fs::read(root.join("outputs/report.json")) {
        Ok(bytes) => Ok((parse_json(&bytes)?, bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && code == Some(2) => {
            Ok((ProtocolJsonValue::Null, Vec::new()))
        }
        Err(error) => Err(error.into()),
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // Only this uniquely created, fixed-prefix test scratch is removed after successful tests.
        if !std::thread::panicking() {
            let _result = fs::remove_dir_all(&self.root);
        }
    }
}

impl Run {
    pub(crate) fn output(&self, role: &str) -> Result<Vec<u8>> {
        Ok(fs::read(self.root.join("outputs").join(role))?)
    }
    pub(crate) fn status(&self) -> Result<&str> {
        Ok(text(field(&self.report, "status")?)?)
    }
    pub(crate) fn state_inputs(&self) -> Result<Inputs> {
        let mut inputs = Vec::new();
        for (role, initial) in [
            ("parameters", "initial_parameters"),
            ("optimizer_state", "initial_optimizer_state"),
            (
                "optimizer_state_tensorpack",
                "initial_optimizer_state_tensorpack",
            ),
            ("neuron_reset_ledger", "initial_neuron_reset_ledger"),
            ("initialization_record", "initialization_record"),
        ] {
            inputs.push((role, self.output(initial)?));
        }
        Ok(inputs)
    }
    pub(crate) fn only_report(&self) -> Result<()> {
        assert_eq!(fs::read_dir(self.root.join("outputs"))?.count(), 1);
        Ok(())
    }
}

pub(crate) fn graph_inputs(initial: &Run) -> Result<Inputs> {
    Ok(vec![
        ("parameters", initial.output("initial_parameters")?),
        ("input", pack("input", &[0.25, -0.5, 0.75, 1.0])?),
        ("target", pack("target", &[0.125, -0.25, 0.5, 0.75])?),
    ])
}

pub(crate) fn training_inputs(initial: &Run) -> Result<Inputs> {
    let mut inputs = initial.state_inputs()?;
    inputs.extend(
        graph_inputs(initial)?
            .into_iter()
            .filter(|(name, _)| *name != "parameters"),
    );
    inputs.push((
        "freeze_selection",
        br#"{"frozen_cohort_ordinals":[]}"#.to_vec(),
    ));
    Ok(inputs)
}

pub(crate) fn pack(name: &str, values: &[f32]) -> Result<Vec<u8>> {
    Ok(encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        vec![2, 2],
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )?])?)
}

pub(crate) fn mutate(
    value: &mut ProtocolJsonValue,
    name: &str,
    replacement: ProtocolJsonValue,
) -> Result<()> {
    let ProtocolJsonValue::Object(fields) = value else {
        return Err("object absent".into());
    };
    let (_, current) = fields
        .iter_mut()
        .find(|(key, _)| key.as_ref() == name)
        .ok_or("member absent")?;
    *current = replacement;
    Ok(())
}

fn artifact_type(role: &str) -> (&'static str, &'static str) {
    match role {
        "initialization_record" => (
            kamerton_configuration::INITIALIZATION_CONTRACT_ID,
            "application/json",
        ),
        "initial_optimizer_state"
        | "initial_neuron_reset_ledger"
        | "optimizer_state"
        | "neuron_reset_ledger"
        | "next_optimizer_state"
        | "next_neuron_reset_ledger" => ("kamerton:optimizer_state:1.0", "application/json"),
        "initialization_input"
        | "freeze_selection"
        | "reset_selection"
        | "activation_cache_report"
        | "gradient_snapshot_report"
        | "capability_evidence"
        | "neuron_reset_event"
        | "parameter_state_report" => (ENGINE_PROTOCOL_CONTRACT_ID, "application/json"),
        "forward_sequence_control" | "train_sequence_control" => {
            (ENGINE_PROTOCOL_CONTRACT_ID, "application/json")
        }
        _ => (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
    }
}
