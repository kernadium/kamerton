//! Black-box `capabilities` queries: executed HIP facts, directory-bound fresh-process equivalence, and
//! parity with the native query.

use std::error::Error;

use cubecl::hip::AmdDevice;
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
use kamerton_cryptography::sha256_hex;
use kamerton_cubecl::query_capabilities;

use super::process_fixture::{ProcessDirectory, output_declaration, request};
#[path = "when_fp16_recipe_is_refused.rs"]
mod fp16_recipe_cases;

pub(crate) const EVIDENCE: &str = "outputs/capability_evidence.json";
const HIP_ROUTE: &str = "rust_cubecl.cubecl_hip.project_owned_cubecl";

/// Returns the exact capabilities request for the HIP route.
pub(crate) fn capabilities_request() -> String {
    request(
        "capabilities",
        "{}",
        "",
        &output_declaration(
            "capability_evidence",
            "kamerton:engine_protocol:1.0",
            "application/json",
            EVIDENCE,
        ),
    )
}

/// Returns the canonical text of one predicate row's identity and value.
pub(crate) fn predicate(route: &str, suffix: &str, value: bool) -> String {
    format!(r#""predicate_id":"{route}.{suffix}","predicate_value":{value}"#)
}

#[test]
fn should_publish_executed_device_facts_when_the_hip_route_is_queried() -> Result<(), Box<dyn Error>>
{
    // Given: one exact capabilities request for the HIP route.
    let directory = ProcessDirectory::new()?;

    // When: the executable queries the HIP device.
    let output = directory.run("capabilities", &capabilities_request())?;

    // Then: the evidence commits before a success report that cites it, with executed presence.
    assert_eq!(output.status.code(), Some(0), "{}", directory.report()?);
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    let report = directory.report()?;
    let evidence = directory.read(EVIDENCE)?;
    assert!(report.contains(&format!("\"sha256\":\"{}\"", sha256_hex(&evidence))));
    assert!(report.contains(r#""target_identity":{"scheme":"hip_gcn_arch_name","value":"gfx"#));
    for (suffix, value) in [
        ("bf16.type_present", true),
        ("fp32.type_present", true),
        ("execution_environment_strict_scalar_semantics", true),
        ("target_identity_observed", true),
    ] {
        assert!(
            report.contains(&predicate(HIP_ROUTE, suffix, value)),
            "{suffix}"
        );
    }
    let evidence = String::from_utf8(evidence)?;
    assert!(evidence.contains("rust_cubecl_capability_evidence/v1"));
    assert!(!evidence.contains("rust_cubecl_capability_evidence/v2"));
    for name in [
        "device_key",
        "assessment_identity",
        "battery_revision",
        "executed_runtime_identity",
        "fixture_identity",
        "predicate_id",
        "predicate_value",
        "witness_results",
    ] {
        assert!(evidence.contains(&format!("\"{name}\":")), "{name}");
    }
    Ok(())
}

#[test]
fn should_publish_directory_bound_equivalent_facts_when_fresh_processes_query_the_hip_route()
-> Result<(), Box<dyn Error>> {
    // Given: two fresh request directories holding the same capabilities request.
    let first = ProcessDirectory::new()?;
    let second = ProcessDirectory::new()?;

    // When: one fresh process queries the HIP route in each.
    let outputs = [
        first.run("capabilities", &capabilities_request())?,
        second.run("capabilities", &capabilities_request())?,
    ];

    // Then: both reports/evidence are identical except their authenticated query directories.
    assert!(outputs.iter().all(|output| output.status.code() == Some(0)));
    for directory in [&first, &second] {
        eprintln!(
            "capability_query={} evidence={} report={}",
            directory.path("").display(),
            String::from_utf8(directory.read(EVIDENCE)?)?,
            directory.report()?,
        );
    }
    assert!(repeat_capability_binding_matches(&first, &second)?);
    Ok(())
}

/// Compare complete capability bytes after deriving only the second query's path binding.
/// The native guard checks ancestor configuration absence from the actual working directory;
/// recording that directory is intentional provenance, not a device capability difference.
pub(crate) fn repeat_capability_binding_matches(
    first: &ProcessDirectory,
    second: &ProcessDirectory,
) -> Result<bool, Box<dyn Error>> {
    let (mut expected, mut report, first_bytes) = authenticated_capability_documents(first)?;
    let (_, actual_report, second_bytes) = authenticated_capability_documents(second)?;
    *checked_directory(&mut expected)? = ProtocolJsonValue::String(
        second
            .path("")
            .canonicalize()?
            .to_str()
            .ok_or("query path is not UTF-8")?
            .into(),
    );
    let expected_bytes = canonicalize_protocol_json(&expected)?;
    rebind_capability_identity(&mut report, &first_bytes, &expected_bytes)?;
    Ok(expected_bytes == second_bytes
        && canonicalize_protocol_json(&report)? == canonicalize_protocol_json(&actual_report)?)
}

fn authenticated_capability_documents(
    directory: &ProcessDirectory,
) -> Result<(ProtocolJsonValue, ProtocolJsonValue, Vec<u8>), Box<dyn Error>> {
    let bytes = directory.read(EVIDENCE)?;
    let mut evidence = parse_json(&bytes)?;
    if bytes != canonicalize_protocol_json(&evidence)? {
        return Err("capability evidence is not canonical JSON".into());
    }
    // current_dir() records the canonical directory, not PathBuf::join("")'s trailing slash.
    let expected_path = directory.path("").canonicalize()?;
    if checked_directory(&mut evidence)?
        != &ProtocolJsonValue::String(
            expected_path
                .to_str()
                .ok_or("query path is not UTF-8")?
                .into(),
        )
    {
        return Err("capability evidence binds another checked directory".into());
    }
    let report_bytes = directory.read("outputs/report.json")?;
    let mut report = parse_json(&report_bytes)?;
    if report_bytes != canonicalize_protocol_json(&report)? {
        return Err("capability report is not canonical JSON".into());
    }
    // Rebinding to the same identity authenticates every retained digest/length first.
    rebind_capability_identity(&mut report, &bytes, &bytes)?;
    Ok((evidence, report, bytes))
}

fn checked_directory(
    value: &mut ProtocolJsonValue,
) -> Result<&mut ProtocolJsonValue, Box<dyn Error>> {
    let mut current = value;
    for name in [
        "runtime_observation",
        "hip_compilation_inputs",
        "native_configuration",
        "checked_directory",
    ] {
        current = member_mut(current, name)?;
    }
    Ok(current)
}

fn member_mut<'a>(
    value: &'a mut ProtocolJsonValue,
    name: &str,
) -> Result<&'a mut ProtocolJsonValue, Box<dyn Error>> {
    let ProtocolJsonValue::Object(members) = value else {
        return Err("capability binding member is not an object".into());
    };
    members
        .iter_mut()
        .find(|(key, _)| key.as_ref() == name)
        .map(|(_, value)| value)
        .ok_or_else(|| format!("capability binding member is missing: {name}").into())
}

fn rebind_capability_identity(
    report: &mut ProtocolJsonValue,
    original: &[u8],
    expected: &[u8],
) -> Result<(), Box<dyn Error>> {
    let original_hash = sha256_hex(original);
    let expected_hash = sha256_hex(expected);
    rebind_evidence_references(
        report,
        &original_hash,
        &expected_hash,
        original.len(),
        expected.len(),
    )?;
    let ProtocolJsonValue::Array(outputs) = member_mut(report, "outputs")? else {
        return Err("capability outputs are not an array".into());
    };
    if outputs.len() != 1
        || member_mut(&mut outputs[0], "name")?
            != &ProtocolJsonValue::String("capability_evidence".into())
    {
        return Err("capability output inventory differs".into());
    }
    replace_bound_string(
        member_mut(&mut outputs[0], "sha256")?,
        &original_hash,
        &expected_hash,
    )?;
    replace_bound_string(
        member_mut(&mut outputs[0], "byte_count")?,
        &original.len().to_string(),
        &expected.len().to_string(),
    )
}

fn rebind_evidence_references(
    value: &mut ProtocolJsonValue,
    original_hash: &str,
    expected_hash: &str,
    original_count: usize,
    expected_count: usize,
) -> Result<(), Box<dyn Error>> {
    match value {
        ProtocolJsonValue::Object(members) => {
            for (name, member) in members {
                match name.as_ref() {
                    "evidence_sha256" => {
                        replace_bound_string(member, original_hash, expected_hash)?
                    }
                    "evidence_byte_count" => replace_bound_string(
                        member,
                        &original_count.to_string(),
                        &expected_count.to_string(),
                    )?,
                    _ => rebind_evidence_references(
                        member,
                        original_hash,
                        expected_hash,
                        original_count,
                        expected_count,
                    )?,
                }
            }
        }
        ProtocolJsonValue::Array(members) => {
            for member in members {
                rebind_evidence_references(
                    member,
                    original_hash,
                    expected_hash,
                    original_count,
                    expected_count,
                )?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn replace_bound_string(
    value: &mut ProtocolJsonValue,
    original: &str,
    expected: &str,
) -> Result<(), Box<dyn Error>> {
    if value != &ProtocolJsonValue::String(original.into()) {
        return Err("capability evidence content identity differs".into());
    }
    *value = ProtocolJsonValue::String(expected.into());
    Ok(())
}

fn seed_capability_binding_fixture(
    directory: &ProcessDirectory,
    checked_path: &std::path::Path,
    diagnostic: &str,
) -> Result<(), Box<dyn Error>> {
    let path = canonicalize_protocol_json(&ProtocolJsonValue::String(
        checked_path
            .canonicalize()?
            .to_str()
            .ok_or("fixture path is not UTF-8")?
            .into(),
    ))?;
    let evidence = format!(
        r#"{{"diagnostic":"{diagnostic}","runtime_observation":{{"hip_compilation_inputs":{{"native_configuration":{{"checked_directory":{}}}}}}}}}"#,
        std::str::from_utf8(&path)?,
    );
    let bytes = canonicalize_protocol_json(&parse_json(evidence.as_bytes())?)?;
    let hash = sha256_hex(&bytes);
    let report = format!(
        r#"{{"capabilities":{{"reference":{{"evidence_sha256":"{hash}","evidence_byte_count":"{}"}}}},"outputs":[{{"name":"capability_evidence","sha256":"{hash}","byte_count":"{}"}}],"status":"success"}}"#,
        bytes.len(),
        bytes.len(),
    );
    directory.write(EVIDENCE, &bytes)?;
    directory.write(
        "outputs/report.json",
        &canonicalize_protocol_json(&parse_json(report.as_bytes())?)?,
    )?;
    Ok(())
}

#[test]
fn should_accept_directory_bound_equivalence_when_only_the_query_directory_changes()
-> Result<(), Box<dyn Error>> {
    // Given: canonical fixture documents with equal facts and authentic distinct directories.
    let first = ProcessDirectory::new()?;
    let second = ProcessDirectory::new()?;
    seed_capability_binding_fixture(&first, &first.path(""), "stable")?;
    seed_capability_binding_fixture(&second, &second.path(""), "stable")?;
    // When: the complete documents are compared through the same path-binding helper.
    let result = repeat_capability_binding_matches(&first, &second)?;
    // Then: the intentional path and its derived content identities are the only differences.
    assert!(result);
    Ok(())
}

#[rstest::rstest]
#[case::wrong_directory("wrong_directory", true)]
#[case::wrong_digest("wrong_digest", true)]
#[case::changed_evidence("changed_evidence", false)]
#[case::changed_report("changed_report", false)]
fn should_refuse_equivalence_when_capability_bindings_or_facts_change(
    #[case] mutation: &str,
    #[case] identity_error: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: canonical fixture documents with authenticated query-specific content identities.
    let first = ProcessDirectory::new()?;
    let second = ProcessDirectory::new()?;
    seed_capability_binding_fixture(&first, &first.path(""), "stable")?;
    seed_capability_binding_fixture(&second, &second.path(""), "stable")?;
    // When: one directory, content digest or unrelated actual fact changes.
    match mutation {
        "wrong_directory" => seed_capability_binding_fixture(&second, &first.path(""), "stable")?,
        "wrong_digest" => {
            let report = second
                .report()?
                .replace(&sha256_hex(&second.read(EVIDENCE)?), &"0".repeat(64));
            second.write("outputs/report.json", report.as_bytes())?;
        }
        "changed_evidence" => {
            seed_capability_binding_fixture(&second, &second.path(""), "changed")?
        }
        "changed_report" => {
            let report = second.report()?.replace("\"success\"", "\"changed\"");
            second.write("outputs/report.json", report.as_bytes())?;
        }
        _ => return Err("unknown focused binding mutation".into()),
    }
    let result = repeat_capability_binding_matches(&first, &second);
    // Then: malformed bindings refuse and no unrelated fact can disappear in a projection.
    if identity_error {
        assert!(result.is_err());
    } else {
        assert!(!result?);
    }
    Ok(())
}

#[rstest::rstest]
#[case::noncanonical_evidence(EVIDENCE, "capability evidence is not canonical JSON")]
#[case::noncanonical_report("outputs/report.json", "capability report is not canonical JSON")]
fn should_refuse_equivalence_when_original_documents_are_not_canonical(
    #[case] document: &str,
    #[case] reason: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: authenticated canonical documents for two distinct query directories.
    let first = ProcessDirectory::new()?;
    let second = ProcessDirectory::new()?;
    seed_capability_binding_fixture(&first, &first.path(""), "stable")?;
    seed_capability_binding_fixture(&second, &second.path(""), "stable")?;
    // When: valid JSON gains whitespace, with its raw content identity updated if necessary.
    let original = second.read(document)?;
    let mut changed = original.clone();
    changed.push(b'\n');
    if document == EVIDENCE {
        let mut report = parse_json(&second.read("outputs/report.json")?)?;
        rebind_capability_identity(&mut report, &original, &changed)?;
        second.write("outputs/report.json", &canonicalize_protocol_json(&report)?)?;
    }
    second.write(document, &changed)?;
    // Then: canonicalization cannot hide a noncanonical-output regression before rebinding.
    let error = repeat_capability_binding_matches(&first, &second)
        .err()
        .ok_or("noncanonical documents unexpectedly matched")?;
    assert_eq!(error.to_string(), reason);
    Ok(())
}

#[test]
fn should_match_the_native_query_when_the_process_reports_hip_capabilities()
-> Result<(), Box<dyn Error>> {
    // Given: the native library's own executed query of the HIP device.
    let native = query_capabilities(&cubecl::Device::Hip(AmdDevice::default()))?;
    let directory = ProcessDirectory::new()?;

    // When: a fresh process answers the capabilities request for the same device.
    let output = directory.run("capabilities", &capabilities_request())?;

    // Then: every dtype row and every executed witness observation is the native one, byte for
    // byte in the retained evidence.
    assert_eq!(output.status.code(), Some(0));
    let evidence = String::from_utf8(directory.read(EVIDENCE)?)?;
    for row in native.data_type_capabilities() {
        let text = format!(
            r#"{{"dtype":"{}","library_accelerated":"not_claimed","native_matrix_core_on_this_device":"not_claimed","type_present":{}}}"#,
            row.data_type().identifier(),
            row.type_present()
                .proven_value()
                .ok_or("native storage readback missing")?
        );
        assert!(evidence.contains(&text), "{text}");
    }
    let witnesses = native.storage_witnesses().ok_or("no witnesses")?;
    for witness in witnesses {
        let bits = witness.observed_bits().ok_or("witness did not execute")?;
        let observed = bits
            .iter()
            .map(|value| format!("\"{value:08x}\""))
            .collect::<Vec<_>>()
            .join(",");
        assert!(evidence.contains(&format!("\"observed_binary32_bits\":[{observed}]")));
    }
    Ok(())
}
