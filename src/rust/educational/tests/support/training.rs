//! Actual executable init-to-train fixtures, with original artifacts retained unchanged.

use crate::fixture::Fixture;
use kamerton_cryptography::sha256_hex;
use kamerton_educational::configuration::{
    AdmittedConfiguration, ConfigurationRecord, LossIdentity, OptimizerConfiguration,
    OptimizerVariant, serialize_configuration,
};
use std::{
    error::Error,
    ffi::OsString,
    fs,
    process::{Command, Output},
};

pub(crate) fn new(bf16: bool, hybrid: bool, ce: bool) -> Result<Fixture, Box<dyn Error>> {
    let loss = if ce {
        LossIdentity::SoftmaxCrossEntropy
    } else {
        LossIdentity::MeanSquaredError
    };
    let mut fixture = Fixture::new(bf16, Some(loss))?;
    let bytes = fixture.configuration.as_bytes();
    let base = AdmittedConfiguration::admit(bytes, bytes.len() as u64, &sha256_hex(bytes))?;
    let variant = if hybrid {
        OptimizerVariant::HybridBlockwiseAdamW8Bit
    } else {
        OptimizerVariant::AdamW32
    };
    let optimizer = OptimizerConfiguration::new(variant, 0.01, 0.9, 0.999, 1.0e-8, 0.1)?;
    let initial = ConfigurationRecord::new(
        *base.model_configuration(),
        Some(optimizer),
        base.execution_configuration().clone(),
        None,
    );
    let training = ConfigurationRecord::new(
        *base.model_configuration(),
        Some(optimizer),
        base.execution_configuration().clone(),
        base.workload_configuration().copied(),
    );
    fixture.configuration = String::from_utf8(serialize_configuration(&training)?)?;
    initialize(
        &mut fixture,
        String::from_utf8(serialize_configuration(&initial)?)?,
    )?;
    fixture.inputs.insert(
        "freeze_selection".into(),
        br#"{"frozen_cohort_ordinals":[]}"#.to_vec(),
    );
    fixture.outputs = [
        "output",
        "backward_output",
        "gradient_snapshot",
        "next_parameters",
        "next_optimizer_state",
        "next_optimizer_state_tensorpack",
        "next_neuron_reset_ledger",
    ]
    .map(str::to_owned)
    .to_vec();
    Ok(fixture)
}

fn initialize(fixture: &mut Fixture, configuration: String) -> Result<(), Box<dyn Error>> {
    let seed = br#"{"parameter_seed":"0x0000000000000123"}"#;
    fs::create_dir(fixture.root.join("initial"))?;
    fs::write(fixture.root.join("seed.json"), seed)?;
    let inputs = format!(
        r#"{{"name":"initialization_input","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","path":"seed.json","byte_count":"{}","sha256":"{}"}}"#,
        seed.len(),
        sha256_hex(seed)
    );
    let outputs = ["initial_parameters", "initialization_record", "initial_optimizer_state_tensorpack", "initial_neuron_reset_ledger", "initial_optimizer_state"]
        .iter().map(|name| {
            let (contract, media) = match *name {
                "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
                "initial_optimizer_state" | "initial_neuron_reset_ledger" => ("kamerton:optimizer_state:1.0", "application/json"),
                _ => (kamerton_tensorpack::CONTRACT_ID, kamerton_tensorpack::MEDIA_TYPE),
            };
            format!(r#"{{"name":"{name}","contract_id":"{contract}","media_type":"{media}","path":"initial/{name}.bin"}}"#)
        }).collect::<Vec<_>>().join(",");
    let request = format!(
        r#"{{"contract_id":"kamerton:engine_protocol:1.0","request_id":"initialize-1","verb":"init","output_directory":"initial","requested_execution":{},"allow_substitution":false,"configuration":{configuration},"inputs":[{inputs}],"expected_outputs":[{outputs}]}}"#,
        fixture.requested_execution
    );
    fs::write(fixture.root.join("initialize.json"), request)?;
    let process = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_educational"))
        .args(["init", "--request"])
        .arg(fixture.root.join("initialize.json"))
        .arg("--report")
        .arg(fixture.root.join("initial/report.json"))
        .output()?;
    if process.status.code() != Some(0) {
        return Err(format!("ordinary init failed: {:?}", process.status.code()).into());
    }
    for (role, source) in [
        ("parameters", "initial_parameters"),
        ("initialization_record", "initialization_record"),
        (
            "optimizer_state_tensorpack",
            "initial_optimizer_state_tensorpack",
        ),
        ("neuron_reset_ledger", "initial_neuron_reset_ledger"),
        ("optimizer_state", "initial_optimizer_state"),
    ] {
        fixture.inputs.insert(
            role.into(),
            fs::read(fixture.root.join("initial").join(format!("{source}.bin")))?,
        );
    }
    Ok(())
}

pub(crate) fn run(fixture: &Fixture, source: bool) -> Result<Output, Box<dyn Error>> {
    run_verb(fixture, "train-step", source)
}

pub(crate) fn run_verb(
    fixture: &Fixture,
    verb: &str,
    source: bool,
) -> Result<Output, Box<dyn Error>> {
    prepare_verb(fixture, verb)?;
    run_written_verb(fixture, verb, source)
}

fn prepare_verb(fixture: &Fixture, verb: &str) -> Result<(), Box<dyn Error>> {
    fixture.write()?;
    fs::write(
        fixture.root.join("request.json"),
        fixture
            .request()
            .replace("\"verb\":\"forward\"", &format!("\"verb\":\"{verb}\"")),
    )?;
    Ok(())
}

pub(crate) fn run_written(fixture: &Fixture, source: bool) -> Result<Output, Box<dyn Error>> {
    run_written_verb(fixture, "train-step", source)
}

pub(crate) fn run_written_verb(
    fixture: &Fixture,
    verb: &str,
    source: bool,
) -> Result<Output, Box<dyn Error>> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_educational"));
    command
        .args([verb, "--request"])
        .arg(fixture.root.join("request.json"))
        .arg("--report")
        .arg(fixture.root.join("outputs/report.json"));
    if source {
        command
            .env("KAMERTON_SOURCE_COMMIT", git_identity("HEAD")?)
            .env("KAMERTON_SOURCE_TREE", git_identity("HEAD^{tree}")?);
    } else {
        command
            .env_remove("KAMERTON_SOURCE_COMMIT")
            .env_remove("KAMERTON_SOURCE_TREE");
    }
    Ok(command.output()?)
}

#[derive(Clone, Copy)]
pub(crate) enum FreezeMode {
    Active,
    AllFrozen,
}

impl FreezeMode {
    pub(crate) const fn from_bool(frozen: bool) -> Self {
        if frozen {
            Self::AllFrozen
        } else {
            Self::Active
        }
    }

    pub(crate) const fn is_frozen(self) -> bool {
        matches!(self, Self::AllFrozen)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TrainingMatrixCase {
    pub(crate) bfloat16: bool,
    pub(crate) hybrid: bool,
    pub(crate) cross_entropy: bool,
    pub(crate) freeze: FreezeMode,
}

pub(crate) mod training_case {
    use super::{FreezeMode, TrainingMatrixCase};

    pub(crate) const BINARY32_ADAMW: TrainingMatrixCase = TrainingMatrixCase {
        bfloat16: false,
        hybrid: false,
        cross_entropy: false,
        freeze: FreezeMode::Active,
    };
    pub(crate) const BFLOAT16_ADAMW: TrainingMatrixCase = TrainingMatrixCase {
        bfloat16: true,
        hybrid: false,
        cross_entropy: false,
        freeze: FreezeMode::Active,
    };
    pub(crate) const BINARY32_HYBRID_CROSS_ENTROPY: TrainingMatrixCase = TrainingMatrixCase {
        bfloat16: false,
        hybrid: true,
        cross_entropy: true,
        freeze: FreezeMode::Active,
    };
    pub(crate) const BFLOAT16_HYBRID_CROSS_ENTROPY: TrainingMatrixCase = TrainingMatrixCase {
        bfloat16: true,
        hybrid: true,
        cross_entropy: true,
        freeze: FreezeMode::Active,
    };
    pub(crate) const BINARY32_ALL_FROZEN: TrainingMatrixCase = TrainingMatrixCase {
        bfloat16: false,
        hybrid: false,
        cross_entropy: false,
        freeze: FreezeMode::AllFrozen,
    };
    pub(crate) const BFLOAT16_HYBRID_ALL_FROZEN: TrainingMatrixCase = TrainingMatrixCase {
        bfloat16: true,
        hybrid: true,
        cross_entropy: false,
        freeze: FreezeMode::AllFrozen,
    };
}

#[derive(Clone, Copy)]
pub(crate) enum SourceBinding {
    Bound,
    Unbound,
}

impl SourceBinding {
    pub(crate) fn for_mutation(mutation: &str) -> Self {
        if mutation == "missing_source_context" {
            Self::Unbound
        } else {
            Self::Bound
        }
    }
}

pub(crate) fn run_bound_exit_code(fixture: &Fixture, verb: &str) -> Result<i32, Box<dyn Error>> {
    run_verb(fixture, verb, true)?
        .status
        .code()
        .ok_or_else(|| format!("{verb} process has no exit code").into())
}

pub(crate) fn assert_refused_verb_without_publication(
    fixture: &Fixture,
    verb: &str,
    binding: SourceBinding,
    expected_code: i32,
) -> Result<String, Box<dyn Error>> {
    let observed = match binding {
        SourceBinding::Unbound => i32::from(run_unbound_verb(fixture, verb)?),
        SourceBinding::Bound => run_bound_exit_code(fixture, verb)?,
    };
    assert_eq!(
        observed,
        expected_code,
        "{}",
        fixture.report().unwrap_or_default()
    );
    assert_eq!(fixture.output_names()?, ["report.json"]);
    let report = fixture.report()?;
    assert!(report.contains("\"snapshots\":[]"));
    assert!(report.contains("\"update_evidence\":null"));
    Ok(report)
}

pub(crate) fn assert_refusal_report(
    fixture: &Fixture,
    result: &Output,
    code: i32,
    reason: &str,
) -> Result<(), Box<dyn Error>> {
    let report = fixture.report()?;
    assert_eq!(result.status.code(), Some(code), "{report}");
    assert!(report.contains(reason), "{report}");
    assert_eq!(fixture.output_names()?, ["report.json"]);
    Ok(())
}

pub(crate) fn run_unbound_verb(fixture: &Fixture, verb: &str) -> Result<u8, Box<dyn Error>> {
    prepare_verb(fixture, verb)?;
    Ok(kamerton_educational::runner::run_process_with_source(
        [
            OsString::from(verb),
            OsString::from("--request"),
            fixture.root.join("request.json").into_os_string(),
            OsString::from("--report"),
            fixture.root.join("outputs/report.json").into_os_string(),
        ],
        None,
    ))
}

pub(crate) fn require_compiled_source(report: &str) -> Result<(), Box<dyn Error>> {
    use crate::report_mutation::{field, initial_element};
    use kamerton_contracts::v1::canonicalize_protocol_json;

    let expected = kamerton_runner_support::SourceContext::from_embedded(include_bytes!(concat!(
        env!("OUT_DIR"),
        "/source-binding.json"
    )))
    .ok_or("test has no authenticated compiled source")?;
    let mut report = crate::source_context::parse_json(report.as_bytes())?;
    let snapshots = field(field(&mut report, "provenance")?, "snapshots")?;
    let producer = field(initial_element(snapshots)?, "producer_identity")?;
    let actual = field(producer, "source")?;
    assert_eq!(
        canonicalize_protocol_json(actual)?,
        canonicalize_protocol_json(&expected.record())?
    );
    Ok(())
}

pub(crate) fn git_identity(object: &str) -> Result<String, Box<dyn Error>> {
    let output = Command::new(crate::source_context::git_executable()?)
        .args(["rev-parse", object])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()?;
    if !output.status.success() {
        return Err("test source context is unavailable".into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

pub(crate) fn output(fixture: &Fixture, role: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(fs::read(
        fixture
            .root
            .join("outputs")
            .join(format!("{role}.tensorpack")),
    )?)
}

pub(crate) fn adopt_produced_state(
    consumer: &mut Fixture,
    producer: &Fixture,
) -> Result<(), Box<dyn Error>> {
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ] {
        consumer
            .inputs
            .insert(role.into(), output(producer, &format!("next_{role}"))?);
    }
    consumer.inputs.insert(
        "initialization_record".into(),
        producer.inputs["initialization_record"].clone(),
    );
    consumer.inputs.insert(
        "parameter_state_report".into(),
        producer.report()?.into_bytes(),
    );
    let event = if producer
        .outputs
        .iter()
        .any(|role| role == "neuron_reset_event")
    {
        Some(output(producer, "neuron_reset_event")?)
    } else {
        producer.inputs.get("last_reset_event").cloned()
    };
    consumer.inputs.remove("last_reset_event");
    if let Some(event) = event {
        consumer.inputs.insert("last_reset_event".into(), event);
    }
    Ok(())
}
