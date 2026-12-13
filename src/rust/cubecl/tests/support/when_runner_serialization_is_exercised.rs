//! Actual HIP-feature rust_cubecl binary's HIP admission/publication, never device qualification.

use std::error::Error;

use kamerton_contracts::v1::{canonicalize_protocol_json, parse_json};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;

use super::PARAMETER_ROLES;
use super::process_fixture::{ProcessDirectory, graph_only_configuration, init_request};

const ORIGINAL_EPSILON: &str = "9.999999974752427e-7";
const MIDPOINT: &str = "102718312891539.62";
const MODEL_IDENTITY: &str = r#"{"block_count":2,"input_width":2,"intermediate_width":3,"model_graph_semantics_id":"residual_swiglu_mlp_v1","model_width":2,"output_bias":true,"output_width":2,"projection_name":"model_sha256","rms_epsilon":102718312891539.62}"#;

#[rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_preserve_canonical_publication_when_hip_wire_spelling_is_normalized(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: one complete HIP init request and its equivalent unordered/exponent spelling.
    let canonical = ProcessDirectory::new()?;
    let reordered = ProcessDirectory::new()?;
    let request = ordinary_request(&canonical, bf16)?;
    let repeated = ordinary_request(&reordered, bf16)?;
    assert_eq!(request, repeated);
    let canonical_request = canonicalize_protocol_json(&parse_json(request.as_bytes())?)?;
    let noncanonical = repeated.replace(MIDPOINT, "1.0271831289153962e14").replace(
        "\"block_count\":2,\"input_width\":2",
        "\"input_width\":2,\"block_count\":2",
    );
    assert_ne!(canonical_request, noncanonical.as_bytes());
    // When: the actual production binary dispatches both to its declared HIP route.
    let first = canonical.run("init", std::str::from_utf8(&canonical_request)?)?;
    let second = reordered.run("init", &noncanonical)?;
    // Then: canonical report, initialization record and parameter bytes are identical.
    assert_eq!(first.status.code(), Some(0), "{}", canonical.report()?);
    assert_eq!(second.status.code(), Some(0), "{}", reordered.report()?);
    assert!(first.stdout.is_empty() && first.stderr.is_empty());
    assert!(second.stdout.is_empty() && second.stderr.is_empty());
    let report = canonical.read("outputs/report.json")?;
    assert_eq!(report, reordered.read("outputs/report.json")?);
    assert_eq!(report, canonicalize_protocol_json(&parse_json(&report)?)?);
    assert!(std::str::from_utf8(&report)?.contains(&sha256_hex(&canonical_request)));
    let record = canonical.read("outputs/initialization_record.bin")?;
    assert_eq!(record, reordered.read("outputs/initialization_record.bin")?);
    assert_eq!(record, canonicalize_protocol_json(&parse_json(&record)?)?);
    assert!(std::str::from_utf8(&record)?.contains(&sha256_hex(MODEL_IDENTITY.as_bytes())));
    assert_eq!(
        canonical.read("outputs/initial_parameters.bin")?,
        reordered.read("outputs/initial_parameters.bin")?
    );
    Ok(())
}

#[rstest]
#[case::unsafe_integer("9007199254740992")]
#[case::overflow("1e309")]
#[case::nan("NaN")]
#[case::positive_infinity("Infinity")]
#[case::duplicate_member("1,\"rms_epsilon\":1")]
fn should_refuse_invalid_wire_before_rust_cubecl_can_publish_any_artifact(
    #[case] replacement: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one complete ordinary HIP request with one invalid wire number/member.
    // When: the actual executable admits its document before device/operation dispatch.
    let directory = run_refused_epsilon_init(replacement, 4)?;
    // Then: exact format refusal leaves report and all initialization destinations absent.
    assert!(!directory.exists("outputs/report.json"));
    Ok(())
}

#[rstest]
#[case::negative_epsilon("-1")]
#[case::normalized_unsafe_integer("9.007199254740992e15")]
fn should_emit_canonical_usage_when_rust_cubecl_configuration_domain_refuses_finite_wire(
    #[case] replacement: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: admitted finite JSON whose canonical epsilon violates configuration syntax/semantics.
    // When: the configuration owner refuses before rust_cubecl can initialize the declared HIP owner.
    let directory = run_refused_epsilon_init(replacement, 2)?;
    // Then: usage is truthfully serialized with no partial initialization publications.
    let report = directory.read("outputs/report.json")?;
    assert_eq!(report, canonicalize_protocol_json(&parse_json(&report)?)?);
    assert!(std::str::from_utf8(&report)?.contains("\"status\":\"usage_or_configuration_error\""));
    Ok(())
}

fn run_refused_epsilon_init(
    replacement: &str,
    expected_code: i32,
) -> Result<ProcessDirectory, Box<dyn Error>> {
    let directory = ProcessDirectory::new()?;
    let request = ordinary_request(&directory, false)?.replace(MIDPOINT, replacement);
    let output = directory.run("init", &request)?;
    assert_eq!(output.status.code(), Some(expected_code));
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    assert!(!directory.exists("outputs/initial_parameters.bin"));
    assert!(!directory.exists("outputs/initialization_record.bin"));
    Ok(directory)
}

fn ordinary_request(directory: &ProcessDirectory, bf16: bool) -> std::io::Result<String> {
    let configuration = graph_only_configuration().replace(ORIGINAL_EPSILON, MIDPOINT);
    let request = init_request(directory, &configuration, &PARAMETER_ROLES)?;
    Ok(if bf16 {
        request
            .replace("cubecl_hip_fp32", "cubecl_hip_bf16")
            .replace("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"bf16\"")
            .replace("\"storage_dtype\":\"fp32\"", "\"storage_dtype\":\"bf16\"")
    } else {
        request
    })
}
