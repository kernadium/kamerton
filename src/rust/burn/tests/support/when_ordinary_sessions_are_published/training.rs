//! Actual initialized Burn training state, contiguous session parity and failure custody.

use super::{CPU_EXECUTION, ProcessDirectory, session_case};
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, LossIdentity, OptimizerConfiguration,
    OptimizerVariant, WorkloadConfiguration, serialize_configuration,
};
use kamerton_contracts::v1::{
    ElementDataType, ProtocolJsonValue, canonicalize_protocol_json, parse_json,
    snapshot_json::{array, field, object, string},
};
use kamerton_cryptography::sha256_hex;
use kamerton_runner_support::ordinary_session::pipe_test_support::{
    SessionCase, assert_closed_response, assert_failed_prefix, assert_prepublication_refusal,
    assert_terminal_refusal, assert_uneven_prefix,
};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};
use std::{collections::BTreeMap, error::Error, fs, path::Path};

pub(super) const STATE_ROLES: [&str; 4] = [
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];

pub(super) struct TrainingFixture {
    configuration: ProtocolJsonValue,
    execution: ProtocolJsonValue,
    pub(super) inputs: BTreeMap<String, Vec<u8>>,
}

impl TrainingFixture {
    pub(super) fn new(execution: &str, dtype: &str, hybrid: bool) -> Result<Self, Box<dyn Error>> {
        let request = super::super::request()
            .replace(super::super::EXECUTION, &execution.replace("bf16", dtype))
            .replace("102718312891539.62", "0.25");
        let base = parse_json(request.as_bytes())?;
        let bytes = canonicalize_protocol_json(
            &field(&base, "configuration").ok_or("configuration absent")?,
        )?;
        let admitted =
            AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &sha256_hex(&bytes))?;
        let variant = if hybrid {
            OptimizerVariant::HybridBlockwiseAdamW8Bit
        } else {
            OptimizerVariant::AdamW32
        };
        let optimizer = OptimizerConfiguration::new(variant, 0.01, 0.9, 0.999, 1.0e-8, 0.1)?;
        let configuration = |workload| -> Result<ProtocolJsonValue, Box<dyn Error>> {
            Ok(parse_json(&serialize_configuration(
                &ConfigurationRecord::new(
                    *admitted.model_configuration(),
                    Some(optimizer),
                    admitted.execution_configuration().clone(),
                    workload,
                ),
            )?)?)
        };
        let mut fixture = Self {
            configuration: configuration(None)?,
            execution: field(&base, "requested_execution").ok_or("execution absent")?,
            inputs: BTreeMap::from([(
                "initialization_input".into(),
                br#"{"parameter_seed":"0x0000000000000123"}"#.to_vec(),
            )]),
        };
        fixture.initialize()?;
        fixture.configuration = configuration(Some(WorkloadConfiguration::new(
            1,
            Some(LossIdentity::MeanSquaredError),
        )?))?;
        fixture.inputs.insert(
            "freeze_selection".into(),
            br#"{"frozen_cohort_ordinals":[]}"#.to_vec(),
        );
        Ok(fixture)
    }

    fn initialize(&mut self) -> Result<(), Box<dyn Error>> {
        let directory = ProcessDirectory::new()?;
        let initial = [
            "initial_parameters",
            "initial_optimizer_state",
            "initial_optimizer_state_tensorpack",
            "initial_neuron_reset_ledger",
            "initialization_record",
        ];
        let request = self.write(&directory, "init", &initial)?;
        let output = directory.run_verb("init", std::str::from_utf8(&request)?)?;
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
        let report = report(&directory)?;
        assert_eq!(field(&report, "status"), Some(string("success")));
        let Some(ProtocolJsonValue::Array(outputs)) = field(&report, "outputs") else {
            return Err("init outputs absent".into());
        };
        let mut inputs = BTreeMap::new();
        for (role, published) in [
            ("parameters", "initial_parameters"),
            ("optimizer_state", "initial_optimizer_state"),
            (
                "optimizer_state_tensorpack",
                "initial_optimizer_state_tensorpack",
            ),
            ("neuron_reset_ledger", "initial_neuron_reset_ledger"),
            ("initialization_record", "initialization_record"),
        ] {
            let reference = outputs
                .iter()
                .find(|value| field(value, "name") == Some(string(published)))
                .ok_or("published state role absent")?;
            let Some(ProtocolJsonValue::String(path)) = field(reference, "path") else {
                return Err("published state path absent".into());
            };
            let bytes = fs::read(directory.root.join(path.as_ref()))?;
            assert_eq!(field(reference, "sha256"), Some(string(sha256_hex(&bytes))));
            assert_eq!(field(reference, "byte_count"), Some(string(bytes.len())));
            inputs.insert(role.into(), bytes);
        }
        self.inputs = inputs;
        Ok(())
    }

    pub(super) fn write(
        &self,
        directory: &ProcessDirectory,
        verb: &str,
        outputs: &[&str],
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        let mut inputs = Vec::new();
        for (role, bytes) in &self.inputs {
            let path = format!("{role}.bin");
            fs::write(directory.root.join(&path), bytes)?;
            let mut reference = artifact(role, &path)
                .object_members()
                .ok_or("reference absent")?
                .to_vec();
            reference.extend([
                ("byte_count".into(), string(bytes.len())),
                ("sha256".into(), string(sha256_hex(bytes))),
            ]);
            inputs.push(ProtocolJsonValue::Object(reference.into()));
        }
        let request = canonicalize_protocol_json(&object(vec![
            ("allow_substitution", ProtocolJsonValue::Boolean(false)),
            ("configuration", self.configuration.clone()),
            ("contract_id", string("kamerton:engine_protocol:1.0")),
            (
                "expected_outputs",
                array(
                    outputs
                        .iter()
                        .map(|role| artifact(role, &format!("out/{role}.bin"))),
                ),
            ),
            ("inputs", array(inputs)),
            ("output_directory", string("out")),
            ("request_id", string("resident-burn-training")),
            ("requested_execution", self.execution.clone()),
            ("verb", string(verb)),
        ]))?;
        fs::write(directory.root.join("request.json"), &request)?;
        Ok(request)
    }

    pub(super) fn training(
        &mut self,
        count: usize,
        frozen: bool,
        late_failure: bool,
    ) -> Result<(), Box<dyn Error>> {
        for ordinal in 0..count {
            self.inputs.insert(
                format!("step_{ordinal:08}_input"),
                tensor("input", [0.25 + ordinal as f32, -0.5])?,
            );
            let values = if late_failure && ordinal == 1 {
                [f32::MAX; 2]
            } else {
                [0.125, -0.25]
            };
            self.inputs.insert(
                format!("step_{ordinal:08}_target"),
                tensor("target", values)?,
            );
        }
        if frozen {
            let bytes = self
                .inputs
                .get("optimizer_state_tensorpack")
                .ok_or("state tensorpack absent")?;
            let tensors = decode_tensorpack(
                bytes,
                &sha256_hex(bytes),
                TensorPackResourceBudget::new(bytes.len() as u64, 64, 1024),
            )?;
            let products = tensors
                .iter()
                .find(|tensor| tensor.name().as_str() == "optimizer_state.first_beta_product")
                .ok_or("cohort products absent")?;
            let count = *products
                .dimensions()
                .first()
                .ok_or("cohort extent absent")?;
            let selection = object(vec![(
                "frozen_cohort_ordinals",
                array((0..count).map(string)),
            )]);
            self.inputs.insert(
                "freeze_selection".into(),
                canonicalize_protocol_json(&selection)?,
            );
        }
        Ok(())
    }

    fn source_configuration(&self) -> Result<ProtocolJsonValue, Box<dyn Error>> {
        Ok(field(
            &parse_json(self.inputs.get("optimizer_state").ok_or("state absent")?)?,
            "configuration_sha256",
        )
        .ok_or("source configuration absent")?)
    }
}

fn artifact(role: &str, path: &str) -> ProtocolJsonValue {
    let (contract, media) = match role {
        "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
        "initial_optimizer_state"
        | "initial_neuron_reset_ledger"
        | "optimizer_state"
        | "neuron_reset_ledger"
        | "next_optimizer_state"
        | "next_neuron_reset_ledger" => ("kamerton:optimizer_state:1.0", "application/json"),
        "initialization_input" | "freeze_selection" | "train_sequence_control" => {
            ("kamerton:engine_protocol:1.0", "application/json")
        }
        _ => (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
    };
    object(vec![
        ("contract_id", string(contract)),
        ("media_type", string(media)),
        ("name", string(role)),
        ("path", string(path)),
    ])
}

pub(super) fn tensor(name: &str, values: [f32; 2]) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        vec![1, 2],
        values.into_iter().flat_map(f32::to_le_bytes).collect(),
    )?])?)
}

pub(super) fn training_case(directory: &ProcessDirectory) -> SessionCase<'_> {
    SessionCase {
        verb: "train",
        output: Path::new("out/next_parameters.bin"),
        ..session_case(directory)
    }
}

pub(super) fn report(directory: &ProcessDirectory) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    Ok(parse_json(&fs::read(
        directory.root.join("out/report.json"),
    )?)?)
}

pub(super) fn require_failure(
    directory: &ProcessDirectory,
    source: ProtocolJsonValue,
) -> Result<(), Box<dyn Error>> {
    let provenance = field(&report(directory)?, "provenance").ok_or("provenance absent")?;
    assert_eq!(
        field(&provenance, "source_state_configuration_sha256"),
        Some(source)
    );
    for role in STATE_ROLES {
        assert!(!directory.root.join(format!("out/{role}.bin")).exists());
    }
    Ok(())
}

fn parity(execution: &str, dtype: &str, hybrid: bool, frozen: bool) -> Result<(), Box<dyn Error>> {
    let mut fixture = TrainingFixture::new(execution, dtype, hybrid)?;
    fixture.training(7, frozen, false)?;
    let ordinary = ProcessDirectory::new()?;
    let session = ProcessDirectory::new()?;
    let request = fixture.write(&ordinary, "train", &STATE_ROLES)?;
    let output = ordinary.run_verb("train", std::str::from_utf8(&request)?)?;
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    fixture.write(&session, "train", &STATE_ROLES)?;
    assert_uneven_prefix(
        training_case(&session),
        &ordinary.root.join("out/next_parameters.bin"),
    )?;
    for role in STATE_ROLES {
        assert_eq!(
            fs::read(ordinary.root.join(format!("out/{role}.bin")))?,
            fs::read(session.root.join(format!("out/{role}.bin")))?
        );
    }
    assert_eq!(
        field(&report(&ordinary)?, "provenance"),
        field(&report(&session)?, "provenance")
    );
    let provenance = field(&report(&session)?, "provenance").ok_or("provenance absent")?;
    assert_eq!(
        field(&provenance, "source_state_configuration_sha256"),
        Some(fixture.source_configuration()?)
    );
    Ok(())
}

#[rstest::rstest]
#[case::binary32_adamw("fp32", false, false)]
#[case::bfloat16_adamw("bf16", false, false)]
#[case::binary32_hybrid("fp32", true, false)]
#[case::bfloat16_hybrid("bf16", true, false)]
#[case::bfloat16_all_frozen("bf16", true, true)]
fn should_match_ordinary_cpu_training_across_uneven_session_prefixes(
    #[case] dtype: &str,
    #[case] hybrid: bool,
    #[case] frozen: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: actual CPU initialization and seven original distinct training pairs.
    // When: ordinary all-at-once and framed 1/2/1/3 consume the same persisted state.
    // Then: all four artifacts and full lineage agree, with no intermediate publication.
    parity(CPU_EXECUTION, dtype, hybrid, frozen)
}

#[cfg(feature = "rocm")]
#[test]
fn should_match_ordinary_rocm_training_across_uneven_session_prefixes() -> Result<(), Box<dyn Error>>
{
    // Given: the ordinary ROCm training fixture across uneven session prefixes.
    // When: the same actual controls select ROCm BF16 without CPU fallback.
    // Then: all artifacts match ordinary execution bit-for-bit.
    parity(super::super::EXECUTION, "bf16", true, false)
}

#[rstest::rstest]
#[case::early_finish("early_finish", 2)]
#[case::trailing_after_finish("trailing_after_finish", 2)]
#[case::truncated_command("truncated_command", 4)]
#[case::excess_work("excess_work", 2)]
fn should_retain_source_without_final_state_on_training_terminal_refusal(
    #[case] fault: &str,
    #[case] exit: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: actual admitted persisted CPU state with three original pairs.
    let mut fixture = TrainingFixture::new(CPU_EXECUTION, "bf16", true)?;
    fixture.training(3, false, false)?;
    let session = ProcessDirectory::new()?;
    fixture.write(&session, "train", &STATE_ROLES)?;
    // When: the shared pipe control sends the malformed terminal command.
    assert_terminal_refusal(training_case(&session), fault, exit)?;
    // Then: only failure with cached source survives, not partial final tensors.
    require_failure(&session, fixture.source_configuration()?)
}

#[rstest::rstest]
#[case::pre_auth("opening")]
#[case::ready_reader("ready_reader")]
#[case::run_reader("run_reader")]
fn should_classify_source_at_the_actual_training_authentication_boundary(
    #[case] phase: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: real init state, optionally corrupted after the request bound its digest.
    let mut fixture = TrainingFixture::new(CPU_EXECUTION, "fp32", false)?;
    fixture.training(3, false, false)?;
    let session = ProcessDirectory::new()?;
    fixture.write(&session, "train", &STATE_ROLES)?;
    let source = if phase == "opening" {
        fs::write(
            session.root.join("parameters.bin"),
            b"invalid authenticated state",
        )?;
        ProtocolJsonValue::Null
    } else {
        fixture.source_configuration()?
    };
    // When: OPEN authentication or a prepared READY/RUN response encounters its actual fault.
    assert_prepublication_refusal(training_case(&session), phase, 4)?;
    // Then: source-null before authentication and real cached source afterwards remain distinct.
    require_failure(&session, source)
}

#[test]
fn should_retire_training_after_nonfinite_loss_follows_an_acknowledged_prefix()
-> Result<(), Box<dyn Error>> {
    // Given: admitted finite FP32 targets overflow only in the second original MSE pair.
    let mut fixture = TrainingFixture::new(CPU_EXECUTION, "fp32", false)?;
    fixture.training(3, false, true)?;
    let session = ProcessDirectory::new()?;
    fixture.write(&session, "train", &STATE_ROLES)?;
    // When: a successful native update is acknowledged before the later numerical refusal.
    assert_failed_prefix(training_case(&session), 3)?;
    // Then: cached source survives but no partial or later state can be published.
    require_failure(&session, fixture.source_configuration()?)
}

#[test]
fn should_preserve_committed_training_after_terminal_transport_failure()
-> Result<(), Box<dyn Error>> {
    // Given: actual CPU training can complete all original pairs before publication.
    let mut fixture = TrainingFixture::new(CPU_EXECUTION, "bf16", true)?;
    fixture.training(3, false, false)?;
    let session = ProcessDirectory::new()?;
    fixture.write(&session, "train", &STATE_ROLES)?;
    // When: FINISHED alone encounters a broken response pipe after commit.
    assert_closed_response(training_case(&session))?;
    // Then: every state artifact and success lineage survive the transport exit.
    for role in STATE_ROLES {
        assert!(!fs::read(session.root.join(format!("out/{role}.bin")))?.is_empty());
    }
    let provenance = field(&report(&session)?, "provenance").ok_or("provenance absent")?;
    assert_eq!(
        field(&provenance, "source_state_configuration_sha256"),
        Some(fixture.source_configuration()?)
    );
    Ok(())
}
