//! CPU-only capability envelope controls; no native query is invoked.

use super::super::{
    admission, execution, run_process, when_ordinary_boundary_is_admitted_tests::Fixture,
};
use super::*;
use kamerton_contracts::v1::canonicalize_protocol_json;
use std::{error::Error, fs};

fn request(configuration: &str, name: &str) -> Result<String, Box<dyn Error>> {
    let execution = String::from_utf8(canonicalize_protocol_json(
        &execution::offerings()
            .first()
            .unwrap_or(&execution::admitted_execution())
            .to_protocol_json(),
    )?)?;
    Ok(format!(
        r#"{{"allow_substitution":false,"configuration":{configuration},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"{name}","path":"out/evidence.json"}}],"inputs":[],"output_directory":"out","request_id":"capabilities-1","requested_execution":{execution},"verb":"capabilities"}}"#
    ))
}

fn execute(fixture: &Fixture, text: &str) -> Result<u8, Box<dyn Error>> {
    fs::write(fixture.0.join("request.json"), text)?;
    Ok(run_process([
        "capabilities".into(),
        "--request".into(),
        fixture.0.join("request.json").into_os_string(),
        "--report".into(),
        fixture.0.join("out/report.json").into_os_string(),
    ]))
}

#[rstest::rstest]
#[case::extra_configuration("{\"extra\":true}", "capability_evidence")]
#[case::foreign_output("{}", "foreign")]
fn should_admit_only_the_empty_exact_capability_envelope_without_querying(
    #[case] configuration: &str,
    #[case] name: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the exact finite route and empty capability configuration/input set.
    let (valid, _) = admission::parse(request("{}", "capability_evidence")?.as_bytes())?;
    assert!(admitted(&valid));
    // When: the configuration or output role differs from the exact capability envelope.
    // Then: each invalid envelope is refused as usage without querying a device.
    let text = request(configuration, name)?;
    let (invalid, _) = admission::parse(text.as_bytes())?;
    assert!(!admitted(&invalid));
    let fixture = Fixture::new()?;
    assert_eq!(execute(&fixture, &text)?, 2);
    let report = fs::read_to_string(fixture.0.join("out/report.json"))?;
    assert!(report.contains("\"status\":\"usage_or_configuration_error\""));
    assert!(report.contains("\"outputs\":[]"));
    assert!(!fixture.0.join("out/evidence.json").exists());
    Ok(())
}

#[cfg(not(any(feature = "cpu", feature = "rocm")))]
#[test]
fn should_report_missing_native_implementation_without_fabricated_evidence()
-> Result<(), Box<dyn Error>> {
    // Given: a valid request addressed to a host-only executable.
    let fixture = Fixture::new()?;
    // When: the ordinary host-only capability command executes the valid envelope.
    assert_eq!(
        execute(&fixture, &request("{}", "capability_evidence")?)?,
        1
    );
    // Then: no CPU fallback or synthetic support report is published.
    let report = fs::read_to_string(fixture.0.join("out/report.json"))?;
    assert!(report.contains("\"capabilities\":null"));
    assert!(report.contains("\"outputs\":[]"));
    assert!(!fixture.0.join("out/evidence.json").exists());
    Ok(())
}

#[cfg(feature = "cpu")]
#[test]
fn should_publish_cpu_capability_evidence_and_refuse_nonempty_inputs() -> Result<(), Box<dyn Error>>
{
    // Given: one exact burn_flex capabilities request plus one invalid request carrying an input.
    let flex = execution::offerings()
        .into_iter()
        .find(|item| item.backend_id() == "burn_flex")
        .ok_or("burn_flex offering absent")?;
    let flex_json = String::from_utf8(canonicalize_protocol_json(&flex.to_protocol_json())?)?;
    let valid_text = format!(
        r#"{{"allow_substitution":false,"configuration":{{}},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"capability_evidence","path":"out/evidence.json"}}],"inputs":[],"output_directory":"out","request_id":"capabilities-cpu","requested_execution":{flex_json},"verb":"capabilities"}}"#
    );
    let with_input_text = valid_text.replace(
        r#""inputs":[]"#,
        r#""inputs":[{"byte_count":"2","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"extra","path":"extra.json","sha256":"44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"}]"#,
    );
    let valid_fixture = Fixture::new()?;
    let invalid_fixture = Fixture::new()?;
    // When: execute both through the actual process capability entrypoint on CPU Flex.
    let valid_exit = execute(&valid_fixture, &valid_text)?;
    let invalid_exit = execute(&invalid_fixture, &with_input_text)?;
    // Then: valid burn_flex publishes report-last capability evidence; non-empty inputs refuse (2).
    assert_eq!(valid_exit, 0);
    let report = fs::read_to_string(valid_fixture.0.join("out/report.json"))?;
    let evidence = fs::read_to_string(valid_fixture.0.join("out/evidence.json"))?;
    assert!(report.contains("\"status\":\"success\""));
    assert!(report.contains("\"capability_evidence\""));
    assert!(evidence.contains("\"rust_burn\""));
    assert!(evidence.contains("\"burn_flex\""));
    assert_eq!(invalid_exit, 2);
    assert!(!invalid_fixture.0.join("out/evidence.json").exists());
    Ok(())
}
