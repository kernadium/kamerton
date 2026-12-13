//! FP16 declines before the CubeCL runtime, independent of whether HIP is available.

use super::{EVIDENCE, ProcessDirectory, capabilities_request};
use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_runner_support::{
    retained_array as array, retained_field as field, retained_json as json, retained_text as text,
};
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::master("master_dtype")]
#[case::compute("compute_dtype")]
#[case::accumulation("accumulation_dtype")]
#[case::storage("storage_dtype")]
fn should_publish_recipe_error_when_any_requested_dtype_is_fp16(
    #[case] field_name: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: an exact HIP request with one recognized FP16 recipe field, not hardware evidence.
    let directory = ProcessDirectory::new()?;
    let request = capabilities_request().replace(
        &format!("\"{field_name}\":\"fp32\""),
        &format!("\"{field_name}\":\"fp16\""),
    );
    // When: the process refuses the recipe without constructing a runtime or doing math.
    let output = directory.run("capabilities", &request)?;
    let report = json(directory.report()?.as_bytes())?;
    // Then: the fixed exit2 reason is retained with no predicate-linked hardware refusal.
    assert_eq!(
        (
            output.status.code(),
            text(field(&report, "status")?)?,
            text(field(field(&report, "error")?, "reason_code")?)?
        ),
        (
            Some(2),
            "usage_or_configuration_error",
            "fp16_not_in_training_recipe"
        )
    );
    assert_eq!(
        text(field(field(&report, "requested_execution")?, field_name)?)?,
        "fp16"
    );
    assert_eq!(field(&report, "refusal")?, &ProtocolJsonValue::Null);
    assert!(array(field(&report, "outputs")?)?.is_empty());
    assert!(array(field(&report, "inputs")?)?.is_empty());
    assert_eq!(field(&report, "capabilities")?, &ProtocolJsonValue::Null);
    assert!(field(field(&report, "error")?, "reached_route").is_err());
    assert!(directory.read(EVIDENCE).is_err());
    Ok(())
}

#[test]
fn should_limit_the_reporter_exception_to_fp16_without_other_substitution()
-> Result<(), Box<dyn Error>> {
    // Given: independently unregistered dtype and configuration recipes for the same HIP reporter.
    let fp16 = ProcessDirectory::new()?;
    let other = ProcessDirectory::new()?;
    let base = capabilities_request();
    let fp16_text = base.replace("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"fp16\"");
    let parsed = json(base.as_bytes())?;
    let configuration = text(field(
        field(&parsed, "requested_execution")?,
        "configuration_id",
    )?)?;
    let other_text = base.replace(configuration, "unregistered_recipe");
    // When: both processes reject structural admission before constructing a HIP runtime.
    let codes = [
        fp16.run("capabilities", &fp16_text)?.status.code(),
        other.run("capabilities", &other_text)?.status.code(),
    ];
    let first = json(fp16.report()?.as_bytes())?;
    assert!(other.report().is_err());
    // Then: only the recognized FP16 refusal names a reporter; no other route is substituted.
    assert_eq!(codes, [Some(2), Some(2)]);
    assert_ne!(
        field(&first, "resolved_execution")?,
        field(&first, "requested_execution")?
    );
    assert!(fp16.read(EVIDENCE).is_err() && other.read(EVIDENCE).is_err());
    Ok(())
}
