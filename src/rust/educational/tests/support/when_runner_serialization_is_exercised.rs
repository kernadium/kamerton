//! Actual rust_educational admission and shared-writer publication, not an executable KAT30 entry.

use std::{error::Error, fs};

use kamerton_contracts::v1::{canonicalize_protocol_json, parse_json};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;

use super::{TestDirectory, request_json};

const MODEL: &str = r#"{"block_count":2,"input_width":2,"intermediate_width":3,"model_width":2,"output_bias":true,"output_width":2,"rms_epsilon":102718312891539.62}"#;
const MODEL_IDENTITY: &str = r#"{"block_count":2,"input_width":2,"intermediate_width":3,"model_graph_semantics_id":"residual_swiglu_mlp_v1","model_width":2,"output_bias":true,"output_width":2,"projection_name":"model_sha256","rms_epsilon":102718312891539.62}"#;

#[rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_publish_canonical_bytes_when_equivalent_number_and_member_order_are_admitted(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: two complete ordinary init requests differing only in JSON spelling/order.
    let canonical = TestDirectory::new()?;
    let reordered = TestDirectory::new()?;
    let request = ordinary_init(&canonical, bf16)?;
    let repeated = ordinary_init(&reordered, bf16)?;
    assert_eq!(request, repeated);
    let canonical_request = canonicalize_protocol_json(&parse_json(request.as_bytes())?)?;
    let noncanonical = repeated
        .replace("102718312891539.62", "1.0271831289153962e14")
        .replace(
            "\"block_count\":2,\"input_width\":2",
            "\"input_width\":2,\"block_count\":2",
        );
    assert_ne!(canonical_request, noncanonical.as_bytes());
    canonical.write_request(std::str::from_utf8(&canonical_request)?)?;
    reordered.write_request(&noncanonical)?;
    // When: both requests execute through the actual production init entry.
    let first = canonical.run("init")?;
    let second = reordered.run("init")?;
    // Then: one canonical request identity and exact emitted bytes survive both spellings.
    assert_eq!(first.status.code(), Some(0));
    assert_eq!(second.status.code(), Some(0));
    assert!(first.stdout.is_empty() && first.stderr.is_empty());
    assert!(second.stdout.is_empty() && second.stderr.is_empty());
    let report = fs::read(canonical.report_path())?;
    assert_eq!(report, fs::read(reordered.report_path())?);
    assert_eq!(report, canonicalize_protocol_json(&parse_json(&report)?)?);
    assert!(std::str::from_utf8(&report)?.contains(&sha256_hex(&canonical_request)));
    let record = fs::read(canonical.root.join("outputs/record.json"))?;
    assert_eq!(
        record,
        fs::read(reordered.root.join("outputs/record.json"))?
    );
    assert_eq!(record, canonicalize_protocol_json(&parse_json(&record)?)?);
    assert!(std::str::from_utf8(&record)?.contains(&sha256_hex(MODEL_IDENTITY.as_bytes())));
    assert_eq!(
        fs::read(canonical.root.join("outputs/parameters.bin"))?,
        fs::read(reordered.root.join("outputs/parameters.bin"))?
    );
    Ok(())
}

fn prepare_replaced_init(replacement: &str) -> Result<TestDirectory, Box<dyn Error>> {
    let directory = TestDirectory::new()?;
    let request = ordinary_init(&directory, false)?.replace("102718312891539.62", replacement);
    directory.write_request(&request)?;
    Ok(directory)
}

#[rstest]
#[case::unsafe_integer("9007199254740992")]
#[case::overflow("1e309")]
#[case::nan("NaN")]
#[case::positive_infinity("Infinity")]
#[case::duplicate_member("1,\"rms_epsilon\":1")]
fn should_refuse_wire_numbers_and_duplicate_members_before_publication(
    #[case] replacement: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: an ordinary request with one raw-number or duplicate-key violation.
    let directory = prepare_replaced_init(replacement)?;
    // When: the actual executable admits its wire document before ordinary dispatch.
    let output = directory.run("init")?;
    // Then: format refusal publishes neither a report nor any initialization artifact.
    assert_eq!(output.status.code(), Some(4));
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    assert!(!directory.report_path().exists());
    assert!(!directory.root.join("outputs/parameters.bin").exists());
    assert!(!directory.root.join("outputs/record.json").exists());
    Ok(())
}

#[rstest]
#[case::negative_epsilon("-1")]
#[case::normalized_unsafe_integer("9.007199254740992e15")]
fn should_publish_canonical_usage_when_finite_configuration_admission_refuses(
    #[case] replacement: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: finite JSON whose canonical number fails the configuration-owned admission domain.
    let directory = prepare_replaced_init(replacement)?;
    // When: wire admission completes and the ordinary configuration owner refuses it.
    let output = directory.run("init")?;
    // Then: an exact usage report is canonical and no partial initialization commits.
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    let report = fs::read(directory.report_path())?;
    assert_eq!(report, canonicalize_protocol_json(&parse_json(&report)?)?);
    assert!(std::str::from_utf8(&report)?.contains("\"status\":\"usage_or_configuration_error\""));
    assert!(!directory.root.join("outputs/parameters.bin").exists());
    assert!(!directory.root.join("outputs/record.json").exists());
    Ok(())
}

fn ordinary_init(directory: &TestDirectory, bf16: bool) -> Result<String, Box<dyn Error>> {
    let seed = br#"{"parameter_seed":"0x0000000000000123"}"#;
    fs::write(directory.root.join("seed.json"), seed)?;
    let outputs = concat!(
        "{\"name\":\"initial_parameters\",\"contract_id\":\"kamerton:tensorpack:1.0\",",
        "\"media_type\":\"application/vnd.kamerton.tensorpack.v1\",\"path\":\"outputs/parameters.bin\"},",
        "{\"name\":\"initialization_record\",\"contract_id\":\"kamerton:initialization:1.0\",",
        "\"media_type\":\"application/json\",\"path\":\"outputs/record.json\"}"
    );
    let mut request = request_json("init", outputs);
    if bf16 {
        request = request
            .replace("cpu_scalar_fp32", "cpu_scalar_bf16")
            .replace("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"bf16\"")
            .replace("\"storage_dtype\":\"fp32\"", "\"storage_dtype\":\"bf16\"");
    }
    let value = parse_json(request.as_bytes())?;
    let execution = value
        .object_members()
        .and_then(|members| {
            members
                .iter()
                .find(|(name, _)| name.as_ref() == "requested_execution")
        })
        .ok_or("requested execution is absent")?;
    let execution = String::from_utf8(canonicalize_protocol_json(&execution.1)?)?;
    let configuration = format!(
        r#"{{"contract_id":"kamerton:configuration:1.0","execution_configuration":{execution},"model_configuration":{MODEL},"optimizer_configuration":null,"workload_configuration":null}}"#
    );
    let input = format!(
        r#"{{"name":"initialization_input","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","path":"seed.json","byte_count":"{}","sha256":"{}"}}"#,
        seed.len(),
        sha256_hex(seed)
    );
    Ok(request
        .replace(
            "\"configuration\":{}",
            &format!("\"configuration\":{configuration}"),
        )
        .replace("\"inputs\":[]", &format!("\"inputs\":[{input}]")))
}
