//! Black-box Given/When/Then coverage for the educational engine executable.

#[path = "support/when_fp16_recipe_is_refused.rs"]
mod fp16_recipe_cases;
#[path = "support/runner_selftest_roster.rs"]
mod selftest_roster;
#[path = "support/when_runner_serialization_is_exercised.rs"]
mod serialization_cases;

use kamerton_runner_support::{
    retained_array as array, retained_field as field, retained_json as json, retained_text as text,
};
use rstest::rstest;
use selftest_roster::{expected_declared_roster_sha256, require_unresolved_numerical};
use std::{
    error::Error,
    ffi::OsString,
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

static TEST_DIRECTORY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[test]
fn should_publish_capabilities_with_complete_build_owned_roster() -> Result<(), Box<dyn Error>> {
    // Given: one exact capabilities request and empty create-once destinations.
    let directory = TestDirectory::new()?;
    directory.write_request(&request_json("capabilities", capability_output()))?;

    // When: the native educational process executes its admitted capability route.
    let output = directory.run("capabilities")?;

    // Then: the report binds retained evidence and the complete build-owned declaration.
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
    assert!(directory.evidence_path().exists());
    let evidence = fs::read_to_string(directory.evidence_path())?;
    for field in [
        "device_key",
        "assessment_identity",
        "battery_revision",
        "executed_runtime_identity",
        "fixture_identity",
        "predicate_id",
        "predicate_value",
        "witness_results",
    ] {
        assert!(evidence.contains(&format!("\"{field}\":")), "{field}");
    }
    assert_eq!(evidence.matches("\"witness_id\":").count(), 25);
    let report = fs::read_to_string(directory.report_path())?;
    assert!(report.contains("\"status\":\"success\""));
    assert!(!report.contains("\"capabilities\":null"));
    let document = json(report.as_bytes())?;
    let expected_roster = expected_declared_roster_sha256()?;
    assert_eq!(
        text(field(
            field(&document, "capabilities")?,
            "selftest_fixture_roster_sha256"
        )?)?,
        expected_roster,
        "capabilities must bind the current eight-row declaration"
    );
    assert_closed_provenance(&report);
    Ok(())
}

#[rstest]
#[case::bf16("bf16")]
#[case::fp32("fp32")]
fn should_publish_completed_selftest_with_actual_common_passes_and_unresolved_numerical_rows(
    #[case] mode: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the existing six applicable rows for each admitted exact route, not case 1b.
    let directory = TestDirectory::new()?;
    let request = request_for_mode("selftest", "", mode);
    assert!(request.contains(&format!("cpu_scalar_{mode}")));
    directory.write_request(&request)?;
    // When: the SHIPPING executable executes its ordinary graph and both optimizer variants.
    let output = directory.run("selftest")?;
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
    let bytes = fs::read(directory.report_path())?;
    let report = json(&bytes)?;
    // Then: all actual identities survive, but unavailable numerical evidence cannot PASS.
    assert_eq!(text(field(&report, "status")?)?, "failed");
    assert_eq!(
        text(field(field(&report, "error")?, "reason_code")?)?,
        "selftest_failed"
    );
    assert!(array(field(&report, "outputs")?)?.is_empty());
    let evidence = field(field(&report, "provenance")?, "selftest")?;
    let expected_roster = expected_declared_roster_sha256()?;
    assert_eq!(
        text(field(evidence, "fixture_roster_sha256")?)?,
        expected_roster,
        "mode={mode}: selftest must bind the same complete current declaration"
    );
    let rows = array(field(evidence, "results")?)?;
    assert_eq!(rows.len(), 6);
    let mut common = 0;
    for row in rows {
        if text(field(row, "comparison_kind")?)? == "exact_bytes" {
            assert_eq!(
                field(row, "expected_identity")?,
                field(row, "observed_identity")?
            );
            assert_eq!(text(field(row, "verdict")?)?, "passed");
            common += 1;
        } else {
            require_unresolved_numerical(row, mode)?;
        }
    }
    assert_eq!(common, 4);
    assert_eq!(fs::read_dir(directory.root.join("outputs"))?.count(), 1);
    Ok(())
}

#[test]
fn should_refuse_unknown_declared_configuration_or_permission() -> Result<(), Box<dyn Error>> {
    // Given: retained route labels with one nonregistered identity substituted.
    for (before, after) in [
        (
            "rust_educational_cpu_scalar_fp32",
            "rust_educational_unknown",
        ),
        (
            "\"materialization_permission\":\"forbid\"",
            "\"materialization_permission\":\"unknown\"",
        ),
    ] {
        let directory = TestDirectory::new()?;
        let valid = request_json("capabilities", capability_output());
        assert!(valid.contains(before));
        directory.write_request(&valid.replace(before, after))?;
        // When: ordinary process admission uses the same finite route set as the roster.
        let output = directory.run("capabilities")?;
        // Then: unknown labels cannot add an undeclared roster route or publish evidence.
        assert_eq!(output.status.code(), Some(2));
        assert!(!directory.evidence_path().exists());
    }
    Ok(())
}

#[test]
fn should_preserve_first_publication_when_process_is_repeated() -> Result<(), Box<dyn Error>> {
    // Given: one successful capability report and its create-once evidence.
    let directory = TestDirectory::new()?;
    directory.write_request(&request_json("capabilities", capability_output()))?;
    assert_eq!(directory.run("capabilities")?.status.code(), Some(0));
    let first_report = fs::read(directory.report_path())?;
    let first_evidence = fs::read(directory.evidence_path())?;

    // When: the same process invocation attempts the occupied destinations again.
    let repeated = directory.run("capabilities")?;

    // Then: create-once refusal leaves both original artifacts intact.
    assert_eq!(repeated.status.code(), Some(4));
    assert_eq!(fs::read(directory.report_path())?, first_report);
    assert_eq!(fs::read(directory.evidence_path())?, first_evidence);
    Ok(())
}

#[test]
fn should_return_usage_without_report_when_process_arguments_are_incomplete()
-> Result<(), Box<dyn Error>> {
    // Given: an invocation missing the frozen report flag and destination.
    let directory = TestDirectory::new()?;

    // When: the process parses the incomplete shell-free argument vector.
    let output = Command::new(engine_binary())
        .args(["forward", "--request"])
        .output()?;

    // Then: it returns usage without stdout, stderr, or invented report evidence.
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
    assert!(!directory.report_path().exists());
    Ok(())
}

#[test]
fn should_return_io_without_report_when_process_input_digest_is_wrong() -> Result<(), Box<dyn Error>>
{
    // Given: one admitted dispatch envelope whose declared input digest contradicts its bytes.
    let directory = TestDirectory::new()?;
    fs::write(directory.root.join("input.bin"), b"abc")?;
    let input = "{\"name\":\"input\",\"contract_id\":\"kamerton:test_input:1.0\",\
                 \"media_type\":\"application/octet-stream\",\"path\":\"input.bin\",\
                 \"byte_count\":\"3\",\"sha256\":\
                 \"0000000000000000000000000000000000000000000000000000000000000000\"}";
    let request =
        request_json("inspect", "").replace("\"inputs\":[]", &format!("\"inputs\":[{input}]"));
    directory.write_request(&request)?;

    // When: process dispatch authenticates inputs before reaching the operation handler.
    let output = directory.run("inspect")?;

    // Then: checksum failure is exit 4 and no reached-operation report is invented.
    assert_eq!(output.status.code(), Some(4));
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
    assert!(!directory.report_path().exists());
    Ok(())
}

#[test]
fn should_publish_usage_when_process_input_extent_is_zero() -> Result<(), Box<dyn Error>> {
    // Given: one forward request with a canonical but forbidden zero-byte input extent.
    let directory = TestDirectory::new()?;
    fs::write(directory.root.join("input.bin"), b"")?;
    let input = "{\"name\":\"input\",\"contract_id\":\"kamerton:test_input:1.0\",\
                 \"media_type\":\"application/octet-stream\",\"path\":\"input.bin\",\
                 \"byte_count\":\"0\",\"sha256\":\
                 \"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\"}";
    let request =
        request_json("forward", "").replace("\"inputs\":[]", &format!("\"inputs\":[{input}]"));
    directory.write_request(&request)?;

    // When: the process validates semantic input identity before authentication.
    let output = directory.run("forward")?;

    // Then: invalid caller metadata is exit 2 with a committed usage report.
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
    let report = fs::read_to_string(directory.report_path())?;
    assert!(report.contains("\"status\":\"usage_or_configuration_error\""));
    assert!(report.contains("input artifact identity is not canonical"));
    assert_closed_provenance(&report);
    Ok(())
}

#[test]
fn should_publish_closed_provenance_when_capabilities_request_is_invalid()
-> Result<(), Box<dyn Error>> {
    // Given: a capabilities request without its required evidence output.
    let directory = TestDirectory::new()?;
    directory.write_request(&request_json("capabilities", ""))?;
    // When: semantic dispatch rejects the malformed route.
    let output = directory.run("capabilities")?;
    // Then: the usage report carries the closed protocol provenance, not a shell-specific object.
    assert_eq!(output.status.code(), Some(2));
    let report = fs::read_to_string(directory.report_path())?;
    assert_closed_provenance(&report);
    Ok(())
}

fn assert_closed_provenance(report: &str) {
    assert!(report.contains(concat!(
        "\"provenance\":{\"selftest\":null,\"snapshots\":[],",
        "\"source_state_configuration_sha256\":null,\"train_steps\":[],\"update_evidence\":null}"
    )));
}

#[test]
fn should_return_usage_without_report_when_process_report_path_escapes()
-> Result<(), Box<dyn Error>> {
    // Given: one valid request whose command-line report path escapes output_directory.
    let directory = TestDirectory::new()?;
    directory.write_request(&request_json("forward", ""))?;
    let unsafe_report = directory.root.join("unsafe-report.json");

    // When: the process resolves the request-bound publication plan.
    let output = Command::new(engine_binary())
        .arg("forward")
        .arg("--request")
        .arg(directory.request_path())
        .arg("--report")
        .arg(&unsafe_report)
        .output()?;

    // Then: lexical path escape is usage and nothing is written outside the output root.
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty());
    assert!(!unsafe_report.exists());
    assert!(!directory.report_path().exists());
    Ok(())
}

#[test]
fn should_return_usage_before_io_when_process_verb_is_unknown() -> Result<(), Box<dyn Error>> {
    // Given: a complete shell-free invocation whose verb is outside the frozen denominator.
    let directory = TestDirectory::new()?;

    // When: the process admits its command line before reading the absent request path.
    let process = Command::new(engine_binary())
        .arg("unknown")
        .arg("--request")
        .arg(directory.request_path())
        .arg("--report")
        .arg(directory.report_path())
        .output()?;

    // Then: caller-owned CLI invalidity remains usage and performs no artifact I/O.
    assert_eq!(process.status.code(), Some(2));
    assert!(process.stdout.is_empty());
    assert!(process.stderr.is_empty());
    assert!(!directory.report_path().exists());
    Ok(())
}

#[test]
fn should_return_usage_without_report_when_request_envelope_is_invalid()
-> Result<(), Box<dyn Error>> {
    // Given: a parsed request whose request identity violates the closed lowercase grammar.
    let directory = TestDirectory::new()?;
    let request = request_json("forward", "").replace("request-1", "Request-1");
    directory.write_request(&request)?;

    // When: the process validates the envelope before minting a publication plan.
    let process = directory.run("forward")?;

    // Then: the request is usage-classified without an unauthenticated error report.
    assert_eq!(process.status.code(), Some(2));
    assert!(!directory.report_path().exists());
    Ok(())
}

#[test]
fn should_return_usage_when_native_invocation_path_contains_nul() {
    // Given: a native invocation carrying a path value impossible in a process argv.
    let arguments = [
        OsString::from("forward"),
        OsString::from("--request"),
        OsString::from("invalid\0request"),
        OsString::from("--report"),
        OsString::from("report.json"),
    ];

    // When: the shared native process adapter validates the shell-free invocation.
    let observed = kamerton_educational::runner::run_process_with_source(arguments, None);

    // Then: invalid CLI syntax is usage rather than a downstream filesystem error.
    assert_eq!(observed, 2);
}

fn request_for_mode(verb: &str, expected_output: &str, mode: &str) -> String {
    request_json(verb, expected_output)
        .replace("cpu_scalar_fp32", &format!("cpu_scalar_{mode}"))
        .replace(
            "\"compute_dtype\":\"fp32\"",
            &format!("\"compute_dtype\":\"{mode}\""),
        )
        .replace(
            "\"storage_dtype\":\"fp32\"",
            &format!("\"storage_dtype\":\"{mode}\""),
        )
}

fn request_json(verb: &str, expected_output: &str) -> String {
    format!(
        "{{\"contract_id\":\"kamerton:engine_protocol:1.0\",\"request_id\":\"request-1\",\
         \"verb\":\"{verb}\",\"output_directory\":\"outputs\",\"requested_execution\":{{\
         \"engine_id\":\"rust_educational\",\"backend_id\":\"cpu_scalar\",\
         \"provider_id\":\"project_owned_scalar\",\
         \"configuration_id\":\"rust_educational_cpu_scalar_fp32\",\
         \"target_id\":\"cpu\",\"device_id\":\"host_cpu\",\
         \"master_dtype\":\"fp32\",\"compute_dtype\":\"fp32\",\
         \"accumulation_dtype\":\"fp32\",\"storage_dtype\":\"fp32\",\
         \"materialization_permission\":\"forbid\"}},\"allow_substitution\":false,\
         \"configuration\":{{}},\"inputs\":[],\"expected_outputs\":[{expected_output}]}}"
    )
}

fn capability_output() -> &'static str {
    "{\"name\":\"capability_evidence\",\"contract_id\":\
     \"kamerton:engine_protocol:1.0\",\"media_type\":\"application/json\",\
     \"path\":\"outputs/capability-evidence.json\"}"
}

fn engine_binary() -> &'static str {
    env!("CARGO_BIN_EXE_kamerton-engine-rust_educational")
}

struct TestDirectory {
    root: PathBuf,
}

impl TestDirectory {
    fn new() -> Result<Self, Box<dyn Error>> {
        let sequence = TEST_DIRECTORY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "kamerton-rust-runner-process-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&root)?;
        fs::create_dir(root.join("outputs"))?;
        Ok(Self { root })
    }

    fn write_request(&self, request: &str) -> Result<(), Box<dyn Error>> {
        fs::write(self.request_path(), request)?;
        Ok(())
    }

    fn run(&self, verb: &str) -> Result<Output, Box<dyn Error>> {
        Ok(Command::new(engine_binary())
            .arg(verb)
            .arg("--request")
            .arg(self.request_path())
            .arg("--report")
            .arg(self.report_path())
            .output()?)
    }

    fn request_path(&self) -> PathBuf {
        self.root.join("request.json")
    }

    fn report_path(&self) -> PathBuf {
        self.root.join("outputs/report.json")
    }

    fn evidence_path(&self) -> PathBuf {
        self.root.join("outputs/capability-evidence.json")
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
