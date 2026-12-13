//! Named-process admission and explicitly selected CPU or ROCm initialization controls.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(any(feature = "cpu", feature = "rocm"))]
use kamerton_contracts::v1::{canonicalize_protocol_json, parse_json};
#[cfg(any(feature = "cpu", feature = "rocm"))]
use kamerton_cryptography::sha256_hex;

static DIRECTORY_SEQUENCE: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "cpu")]
#[path = "support/when_ordinary_sessions_are_published.rs"]
mod when_ordinary_sessions_are_published;
#[cfg(feature = "cpu")]
#[path = "support/when_ordinary_verbs_are_chained.rs"]
mod when_ordinary_verbs_are_chained;
#[cfg(feature = "cpu")]
#[path = "support/when_resident_forward_is_published.rs"]
mod when_resident_forward_is_published;
#[cfg(feature = "rocm")]
#[path = "support/when_tuning_store_is_named.rs"]
mod when_tuning_store_is_named;
#[cfg(feature = "cpu")]
const CPU_EXECUTION: &str = r#"{"accumulation_dtype":"fp32","backend_id":"burn_flex","compute_dtype":"bf16","configuration_id":"rust_burn_flex_bf16","device_id":"cpu_host","engine_id":"rust_burn","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"burn","storage_dtype":"bf16","target_id":"cpu"}"#;
#[cfg(any(feature = "rocm", not(feature = "cpu")))]
const EXECUTION: &str = r#"{"accumulation_dtype":"fp32","backend_id":"burn_rocm","compute_dtype":"bf16","configuration_id":"rust_burn_rocm_bf16","device_id":"hip_device_0","engine_id":"rust_burn","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"burn","storage_dtype":"bf16","target_id":"hip"}"#;
#[cfg(all(feature = "cpu", not(feature = "rocm")))]
const EXECUTION: &str = r#"{"accumulation_dtype":"fp32","backend_id":"burn_flex","compute_dtype":"bf16","configuration_id":"rust_burn_flex_bf16","device_id":"cpu_host","engine_id":"rust_burn","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"burn","storage_dtype":"bf16","target_id":"cpu"}"#;

#[cfg(feature = "cpu")]
#[rstest::rstest]
#[case::bf16("bf16")]
#[case::fp32("fp32")]
fn should_publish_repeatable_cpu_initialization_when_the_store_is_explicit(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: independently written CPU execution identities and the existing initialization fixture.
    let execution = CPU_EXECUTION.replace("bf16", dtype);
    let request = request().replace(EXECUTION, &execution).replace(
        "\"workload_configuration\":{\"batch_size\":1,\"loss_identity\":null}",
        "\"workload_configuration\":null",
    );
    let request = canonicalize_protocol_json(&parse_json(request.as_bytes())?)?;
    let first = ProcessDirectory::new()?;
    let second = ProcessDirectory::new()?;
    // When: two actual CPU CLI processes initialize the same explicit store selection.
    for directory in [&first, &second] {
        fs::write(
            directory.root.join("seed.json"),
            br#"{"parameter_seed":"0x0000000000000123"}"#,
        )?;
        let output = directory.run(std::str::from_utf8(&request)?)?;
        assert_eq!(
            output.status.code(),
            Some(0),
            "{}",
            fs::read_to_string(directory.root.join("out/report.json"))?
        );
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
        assert_native_initialization(directory, &request)?;
    }
    // Then: reports retain the exact CPU identity and all artifact bytes repeat exactly.
    for relative in ["out/report.json", "out/record.json", "out/parameters.tpk"] {
        assert_eq!(
            fs::read(first.root.join(relative))?,
            fs::read(second.root.join(relative))?
        );
    }
    Ok(())
}

#[cfg(feature = "cpu")]
#[rstest::rstest]
#[case::bf16("bf16")]
#[case::optional_fp32("fp32")]
fn should_publish_actual_six_row_selftest_when_the_cpu_route_has_no_elementary_binding(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    use kamerton_contracts::v1::snapshot_json::{field, string};
    // Given: an explicit production CPU route and its empty retained-roster request.
    let execution = CPU_EXECUTION.replace("bf16", dtype);
    let request = format!(
        r#"{{"allow_substitution":false,"configuration":{{}},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"out","request_id":"selftest-1","requested_execution":{execution},"verb":"selftest"}}"#
    );
    let request = canonicalize_protocol_json(&parse_json(request.as_bytes())?)?;
    let first = ProcessDirectory::new()?;
    let second = ProcessDirectory::new()?;
    for directory in [&first, &second] {
        // When: actual native graph and optimizer observations reach the public report writer.
        let output = directory.run_verb("selftest", std::str::from_utf8(&request)?)?;
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
        let report = parse_json(&fs::read(directory.root.join("out/report.json"))?)?;
        assert_eq!(field(&report, "status"), Some(string("failed")));
        assert_eq!(
            field(&report, "resolved_execution"),
            Some(parse_json(execution.as_bytes())?)
        );
        let provenance = field(&report, "provenance").ok_or("provenance absent")?;
        let selftest = field(&provenance, "selftest").ok_or("selftest evidence absent")?;
        let results = field(&selftest, "results").ok_or("selftest results absent")?;
        let kamerton_contracts::v1::ProtocolJsonValue::Array(rows) = results else {
            return Err("selftest results not an array".into());
        };
        // Then: the same four actual common outputs pass; original numerical slots stay unresolved.
        assert_eq!(rows.len(), 6);
        assert_eq!(
            rows.iter()
                .filter(|row| field(row, "verdict") == Some(string("passed")))
                .count(),
            4
        );
        let mut unresolved = 0;
        for row in rows
            .iter()
            .filter(|row| field(row, "verdict") == Some(string("failed")))
        {
            let evidence = field(row, "comparison_evidence").ok_or("row evidence absent")?;
            let numerical = field(&evidence, "results").ok_or("numerical results absent")?;
            let kamerton_contracts::v1::ProtocolJsonValue::Array(records) = numerical else {
                return Err("numerical results not an array".into());
            };
            for record in records {
                assert_eq!(field(&record, "status"), Some(string("no_evidence")));
                assert_eq!(
                    field(&record, "reason_id"),
                    Some(string("unresolved_elementary_function_envelope"))
                );
                assert!(
                    matches!(field(&record, "detail_ids"), Some(kamerton_contracts::v1::ProtocolJsonValue::Array(ids)) if !ids.is_empty())
                );
                unresolved += 1;
            }
        }
        assert_eq!(unresolved, 10);
        assert_eq!(fs::read_dir(directory.root.join("out"))?.count(), 1);
    }
    assert_eq!(
        fs::read(first.root.join("out/report.json"))?,
        fs::read(second.root.join("out/report.json"))?
    );
    Ok(())
}

#[test]
fn should_return_usage_when_registry_named_executable_receives_no_invocation()
-> Result<(), Box<dyn Error>> {
    // Given: Cargo's actual build of the executable named by the rust_burn source identity.
    let executable = env!("CARGO_BIN_EXE_kamerton-engine-rust_burn");
    assert_eq!(
        Path::new(executable)
            .file_stem()
            .and_then(|name| name.to_str()),
        Some("kamerton-engine-rust_burn")
    );

    // When: The real process receives no invocation and therefore cannot reach device work.
    let output = Command::new(executable).output()?;

    // Then: It returns the shared usage class with no report or output bytes.
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
    Ok(())
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
#[test]
fn should_publish_identical_canonical_usage_when_offered_init_refuses_workload_before_device()
-> Result<(), Box<dyn Error>> {
    // Given: the actual compiled route tuple with a workload forbidden for ordinary init.
    let canonical = ProcessDirectory::new()?;
    let reordered = ProcessDirectory::new()?;
    let request = request();
    let canonical_request = canonicalize_protocol_json(&parse_json(request.as_bytes())?)?;
    let noncanonical = request
        .replace("102718312891539.62", "1.0271831289153962e14")
        .replace(
            "\"block_count\":1,\"input_width\":2",
            "\"input_width\":2,\"block_count\":1",
        );
    assert_ne!(canonical_request, noncanonical.as_bytes());
    // When: both actual production invocations reach ordinary configuration admission.
    let first = canonical.run(std::str::from_utf8(&canonical_request)?)?;
    let second = reordered.run(&noncanonical)?;
    // Then: the exact pre-device semantic refusal is canonical with no numerical result.
    assert_eq!(first.status.code(), Some(2));
    assert_eq!(second.status.code(), Some(2));
    assert!(first.stdout.is_empty() && first.stderr.is_empty());
    assert!(second.stdout.is_empty() && second.stderr.is_empty());
    let report = fs::read(canonical.root.join("out/report.json"))?;
    assert_eq!(report, fs::read(reordered.root.join("out/report.json"))?);
    assert_eq!(report, canonicalize_protocol_json(&parse_json(&report)?)?);
    let report = std::str::from_utf8(&report)?;
    assert!(report.contains("init requires null workload_configuration"));
    assert!(report.contains("\"status\":\"usage_or_configuration_error\""));
    assert!(report.contains(&sha256_hex(&canonical_request)));
    assert_eq!(fs::read_dir(canonical.root.join("out"))?.count(), 1);
    assert_eq!(fs::read_dir(reordered.root.join("out"))?.count(), 1);
    Ok(())
}

#[rstest::rstest]
#[case::unsafe_integer("9007199254740992")]
#[case::overflow("1e309")]
#[case::nan("NaN")]
#[case::positive_infinity("Infinity")]
#[case::duplicate_member("1,\"rms_epsilon\":1")]
fn should_refuse_before_native_dispatch_when_wire_numbers_or_members_are_invalid(
    #[case] number: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one exact offered-route request with a raw wire violation.
    let directory = ProcessDirectory::new()?;
    let request = request().replace("102718312891539.62", number);
    // When: the actual shipped-target entry parses it before any native binding.
    let output = directory.run(&request)?;
    // Then: format refusal cannot publish a report or bind a device/result owner.
    assert_eq!(output.status.code(), Some(4), "{number}");
    assert!(
        output.stdout.is_empty() && output.stderr.is_empty(),
        "{number}"
    );
    assert_eq!(
        fs::read_dir(directory.root.join("out"))?.count(),
        0,
        "{number}"
    );
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_publish_identical_native_initialization_when_equivalent_requests_are_admitted()
-> Result<(), Box<dyn Error>> {
    // Given: equivalent valid requests for the exact offered native BF16 execution identity.
    let canonical = ProcessDirectory::new()?;
    let reordered = ProcessDirectory::new()?;
    let seed = br#"{"parameter_seed":"0x0000000000000123"}"#;
    for directory in [&canonical, &reordered] {
        fs::write(directory.root.join("seed.json"), seed)?;
    }
    let request = request().replace(
        "\"workload_configuration\":{\"batch_size\":1,\"loss_identity\":null}",
        "\"workload_configuration\":null",
    );
    let canonical_request = canonicalize_protocol_json(&parse_json(request.as_bytes())?)?;
    let noncanonical = request
        .replace("102718312891539.62", "1.0271831289153962e14")
        .replace(
            "\"block_count\":1,\"input_width\":2",
            "\"input_width\":2,\"block_count\":1",
        );
    assert_ne!(canonical_request, noncanonical.as_bytes());
    // When: both real executables initialize, synchronize and publish their native generation.
    let first = canonical.run(std::str::from_utf8(&canonical_request)?)?;
    let second = reordered.run(&noncanonical)?;
    for (directory, output) in [(&canonical, first), (&reordered, second)] {
        assert_eq!(
            output.status.code(),
            Some(0),
            "{}",
            fs::read_to_string(directory.root.join("out/report.json"))?
        );
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
        assert_native_initialization(directory, &canonical_request)?;
    }
    // Then: canonical identity and every published byte agree without route substitution.
    for relative in ["out/report.json", "out/record.json", "out/parameters.tpk"] {
        assert_eq!(
            fs::read(canonical.root.join(relative))?,
            fs::read(reordered.root.join(relative))?,
            "{relative}"
        );
    }
    Ok(())
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn assert_native_initialization(
    directory: &ProcessDirectory,
    request: &[u8],
) -> Result<(), Box<dyn Error>> {
    use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
    use kamerton_contracts::v1::{SuccessfulProducerReport, request_schema};

    let envelope = request_schema::parse_request_envelope(parse_json(request)?)?;
    let configuration = canonicalize_protocol_json(envelope.configuration())?;
    let admitted = AdmittedConfiguration::admit(
        &configuration,
        configuration.len() as u64,
        &sha256_hex(&configuration),
    )?;
    let report = fs::read(directory.root.join("out/report.json"))?;
    let producer = SuccessfulProducerReport::decode(&report)
        .map_err(|error| format!("native init report: {error:?}"))?;
    assert_eq!(producer.verb(), "init");
    assert_eq!(
        producer.requested_execution(),
        envelope.requested_execution()
    );
    assert_eq!(
        producer.resolved_execution(),
        envelope.requested_execution()
    );
    assert_eq!(
        producer.input("initialization_input"),
        envelope.inputs().first()
    );
    assert!(std::str::from_utf8(&report)?.contains(&sha256_hex(request)));
    let mut products = Vec::new();
    for role in ["initialization_record", "initial_parameters"] {
        let reference = producer.output(role).ok_or("missing init product")?;
        let bytes = fs::read(directory.root.join(reference.path()))?;
        assert_eq!(reference.byte_count(), bytes.len().to_string());
        assert_eq!(reference.sha256(), sha256_hex(&bytes));
        products.push(bytes);
    }
    let record = InitializationRecord::admit(
        &products[0],
        products[0].len() as u64,
        &sha256_hex(&products[0]),
        admitted.model_configuration(),
    )?;
    assert_eq!(record.parameter_seed(), 0x123);
    assert!(record.initial_state_tensorpack().is_none());
    assert_eq!(
        record.parameter_tensorpack(),
        producer
            .output("initial_parameters")
            .ok_or("missing parameters")?
    );
    let model_identity = r#"{"block_count":1,"input_width":2,"intermediate_width":3,"model_graph_semantics_id":"residual_swiglu_mlp_v1","model_width":2,"output_bias":false,"output_width":2,"projection_name":"model_sha256","rms_epsilon":102718312891539.62}"#;
    assert!(std::str::from_utf8(&products[0])?.contains(&sha256_hex(model_identity.as_bytes())));
    assert_native_parameter_inventory(&products[1], &record, admitted.model_configuration())?;
    assert_eq!(fs::read_dir(directory.root.join("out"))?.count(), 3);
    Ok(())
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
fn assert_native_parameter_inventory(
    bytes: &[u8],
    record: &kamerton_configuration::InitializationRecord,
    model: &kamerton_configuration::ModelConfiguration,
) -> Result<(), Box<dyn Error>> {
    use kamerton_configuration::ParameterShapePlan;
    use kamerton_contracts::v1::ElementDataType;
    use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack};

    let parameters = decode_tensorpack(
        bytes,
        record.parameter_tensorpack().sha256(),
        TensorPackResourceBudget::new(bytes.len() as u64, 16, 1024),
    )?;
    let plan = ParameterShapePlan::new(model);
    assert_eq!(plan.parameter_count(), 7);
    assert_eq!(parameters.len() as u64, plan.parameter_count());
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let parameter = parameters
            .iter()
            .find(|value| value.name().as_str() == descriptor.canonical_name())
            .ok_or("missing native master parameter")?;
        assert_eq!(parameter.data_type(), ElementDataType::Binary32);
        assert_eq!(parameter.shape(), descriptor.shape());
        assert!(
            parameter
                .payload()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|word| { f32::from_le_bytes(*word).is_finite() })
        );
    }
    Ok(())
}

fn request() -> String {
    kamerton_host_runner::test_support::init_request_json(
        EXECUTION,
        "102718312891539.62",
        r#"{"batch_size":1,"loss_identity":null}"#,
        39,
        "84d725d07b4f41850e09aee4ec3dd92504da5b0d846ed1fa0abce71296db5000",
    )
}

struct ProcessDirectory {
    root: PathBuf,
}

impl ProcessDirectory {
    fn new() -> std::io::Result<Self> {
        let sequence = DIRECTORY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "kamerton-burn-binary-host-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&root)?;
        fs::create_dir(root.join("out"))?;
        Ok(Self { root })
    }

    fn run(&self, request: &str) -> std::io::Result<Output> {
        self.run_verb("init", request)
    }

    fn run_verb(&self, verb: &str, request: &str) -> std::io::Result<Output> {
        self.run_with_environment(verb, request, &[])
    }

    /// Runs the executable with these environment variables added to the inherited ones.
    fn run_with_environment(
        &self,
        verb: &str,
        request: &str,
        environment: &[(&str, &str)],
    ) -> std::io::Result<Output> {
        fs::write(self.root.join("request.json"), request)?;
        Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_burn"))
            .args([
                verb,
                "--request",
                "request.json",
                "--report",
                "out/report.json",
            ])
            .envs(environment.iter().copied())
            .current_dir(&self.root)
            .output()
    }
}

impl Drop for ProcessDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
