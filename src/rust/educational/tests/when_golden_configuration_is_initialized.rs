//! The canonical golden configurations and the .NET codec oracle, consumed by the
//! educational engine through its real executable and its public configuration codec.
//!
//! Ordinary tests compare every golden configuration copy with its current suite role.
//! Current `v1` suite, fp32 variant of each case.
//! Each golden constant is compared byte-for-byte with the independently retained artifact.
//! Init binds a training configuration to this engine by replacing only the execution section
//! (the request configuration names the executing engine) and setting the workload to null
//! (NAMESPACE-001 init requirement); model and optimizer bytes stay exactly as the goldens write
//! them. Oracle bytes match the current eleven-field payload construction (not its identity
//! constants) in `ConfigurationCodecTestData` in
//! `src/dotnet/Kamerton.Educational.Tests/Configuration/ConfigurationCodecTests.cs`.

use kamerton_cryptography::sha256_hex;

#[path = "../../test_support/golden.rs"]
mod golden;
use kamerton_configuration::test_support::golden_configuration::{
    ADAMW32_CROSS_ENTROPY_CASE, ADAMW32_MSE_CASE, ADVERSARIAL_CASE, BENIGN_CROSS_ENTROPY,
    BENIGN_MSE, GoldenCase, HYBRID_CROSS_ENTROPY_CASE, bind_to_init,
};
use kamerton_educational::configuration::AdmittedConfiguration;
use rstest::rstest;
use std::{
    error::Error,
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

static SEQUENCE: AtomicU64 = AtomicU64::new(0);

const REQUESTED_EXECUTION: &str = r#"{"accumulation_dtype":"fp32","backend_id":"cpu_scalar","compute_dtype":"fp32","configuration_id":"rust_educational_cpu_scalar_fp32","device_id":"host_cpu","engine_id":"rust_educational","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_scalar","storage_dtype":"fp32","target_id":"cpu"}"#;
const SEED: &[u8] = br#"{"parameter_seed":"0x0000000000000123"}"#;
const TENSORPACK: (&str, &str) = (
    "kamerton:tensorpack:1.0",
    "application/vnd.kamerton.tensorpack.v1",
);
const OPTIMIZER_STATE: (&str, &str) = ("kamerton:optimizer_state:1.0", "application/json");

#[rstest]
#[case::adversarial_cross_entropy_biasless(&ADVERSARIAL_CASE)]
#[case::adamw32_mse_biasless(&ADAMW32_MSE_CASE)]
#[case::adamw32_cross_entropy_output_bias(&ADAMW32_CROSS_ENTROPY_CASE)]
#[case::hybrid_cross_entropy_output_bias(&HYBRID_CROSS_ENTROPY_CASE)]
fn should_reproduce_golden_lineage_when_golden_training_configuration_initializes(
    #[case] golden: &GoldenCase,
) -> Result<(), Box<dyn Error>> {
    // Given: the exact golden configuration bound to this engine, its seed, and golden paths.
    assert_eq!(
        golden.configuration.as_bytes(),
        golden::artifact(golden.roster_id, "fp32", "configuration")?
    );
    let directory = Directory::new()?;
    write_init_request(golden, &directory)?;

    // When: the black-box executable runs init exactly as the protocol harness does.
    let output = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_educational"))
        .args(["init", "--request"])
        .arg(directory.path("request.json"))
        .arg("--report")
        .arg(directory.path("objects/report.json"))
        .output()?;

    // Then: the golden configuration is admitted and the golden initialization lineage results.
    assert_eq!(output.status.code(), Some(0), "{}", directory.report());
    let record = fs::read_to_string(directory.path("objects/record.json"))?;
    let expected_record = golden::artifact(golden.roster_id, "fp32", "initialization_record")?;
    let expected_document = kamerton_runner_support::retained_json(&expected_record)?;
    let observed_document = kamerton_runner_support::retained_json(record.as_bytes())?;
    assert_eq!(
        kamerton_runner_support::retained_field(&observed_document, "model_sha256")?,
        kamerton_runner_support::retained_field(&expected_document, "model_sha256")?,
    );
    let expected_state = golden::artifact(
        golden.roster_id,
        "fp32",
        "initial_optimizer_state_tensorpack",
    )?;
    assert_eq!(
        fs::read(directory.path(&golden_path(&expected_state)))?,
        expected_state
    );
    if golden.seeded_parameters {
        let expected_parameters = golden::artifact(golden.roster_id, "fp32", "initial_parameters")?;
        assert_eq!(
            fs::read(directory.path(&golden_path(&expected_parameters)))?,
            expected_parameters
        );
        assert_eq!(record.as_bytes(), expected_record);
        assert_eq!(
            fs::read(directory.path("objects/ledger.json"))?,
            golden::artifact(golden.roster_id, "fp32", "initial_neuron_reset_ledger")?
        );
    }
    Ok(())
}

#[rstest]
#[case::benign_mse(BENIGN_MSE, "1a")]
#[case::benign_cross_entropy(BENIGN_CROSS_ENTROPY, "1b")]
fn should_match_the_current_golden_when_a_benign_configuration_is_copied(
    #[case] payload: &str,
    #[case] roster: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a graph-only fixture copy whose training counterparts are checked during init.
    let expected = golden::artifact(roster, "fp32", "configuration")?;
    // When: the ordinary test reads its independently retained current-suite artifact.
    // Then: the copied graph configuration stays byte-exact without an expected digest pin.
    assert_eq!(payload.as_bytes(), expected);
    Ok(())
}

kamerton_configuration::configuration_codec_contract_tests!(
    AdmittedConfiguration::admit,
    sha256_hex
);

fn write_init_request(golden: &GoldenCase, directory: &Directory) -> Result<(), Box<dyn Error>> {
    fs::write(directory.path("seed.json"), SEED)?;
    let parameters = golden_path(&golden::artifact(
        golden.roster_id,
        "fp32",
        "initial_parameters",
    )?);
    let state = golden_path(&golden::artifact(
        golden.roster_id,
        "fp32",
        "initial_optimizer_state_tensorpack",
    )?);
    for path in [&parameters, &state] {
        let parent = directory
            .path(path)
            .parent()
            .map(PathBuf::from)
            .ok_or("parent")?;
        fs::create_dir_all(parent)?;
    }
    let outputs = [
        output("initial_parameters", TENSORPACK, &parameters),
        output(
            "initialization_record",
            ("kamerton:initialization:1.0", "application/json"),
            "objects/record.json",
        ),
        output("initial_optimizer_state_tensorpack", TENSORPACK, &state),
        output(
            "initial_neuron_reset_ledger",
            OPTIMIZER_STATE,
            "objects/ledger.json",
        ),
        output(
            "initial_optimizer_state",
            OPTIMIZER_STATE,
            "objects/descriptor.json",
        ),
    ]
    .join(",");
    let seed = format!(
        r#"{{"byte_count":"{}","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"initialization_input","path":"seed.json","sha256":"{}"}}"#,
        SEED.len(),
        sha256_hex(SEED)
    );
    let configuration = bind_to_init(golden.configuration, REQUESTED_EXECUTION)?;
    let request = format!(
        r#"{{"allow_substitution":false,"configuration":{configuration},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{outputs}],"inputs":[{seed}],"output_directory":"objects","request_id":"golden-init-1","requested_execution":{REQUESTED_EXECUTION},"verb":"init"}}"#
    );
    fs::write(directory.path("request.json"), request)?;
    Ok(())
}

fn output(role: &str, kind: (&str, &str), path: &str) -> String {
    format!(
        r#"{{"contract_id":"{}","media_type":"{}","name":"{role}","path":"{path}"}}"#,
        kind.0, kind.1
    )
}

fn golden_path(bytes: &[u8]) -> String {
    let digest = sha256_hex(bytes);
    format!("objects/sha256/{}/{digest}", &digest[..2])
}

struct Directory {
    root: PathBuf,
}

impl Directory {
    fn new() -> std::io::Result<Self> {
        let root = std::env::temp_dir().join(format!(
            "kamerton-rust-golden-init-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root)?;
        fs::create_dir(root.join("objects"))?;
        Ok(Self { root })
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.root.join(relative)
    }

    fn report(&self) -> String {
        fs::read_to_string(self.path("objects/report.json")).unwrap_or_default()
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
