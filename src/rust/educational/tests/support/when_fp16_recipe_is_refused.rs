//! Recognized FP16 recipe requests fail before capability or numerical work.

use super::*;
use rstest::rstest;

#[rstest]
#[case::master("master_dtype")]
#[case::compute("compute_dtype")]
#[case::accumulation("accumulation_dtype")]
#[case::storage("storage_dtype")]
fn should_publish_recipe_error_when_any_requested_dtype_is_fp16(
    #[case] field_name: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one otherwise ordinary capabilities request with recognized FP16 in its recipe.
    let directory = TestDirectory::new()?;
    let request = request_json("capabilities", capability_output()).replace(
        &format!("\"{field_name}\":\"fp32\""),
        &format!("\"{field_name}\":\"fp16\""),
    );
    directory.write_request(&request)?;
    // When: the shipping executable admits the recipe before querying or doing math.
    let output = directory.run("capabilities")?;
    let report = json(&fs::read(directory.report_path())?)?;
    // Then: exit2 is a recipe usage error, not a fabricated hardware-negative refusal.
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(
        text(field(&report, "status")?)?,
        "usage_or_configuration_error"
    );
    assert_eq!(
        text(field(field(&report, "error")?, "reason_code")?)?,
        "fp16_not_in_training_recipe"
    );
    assert_eq!(
        field(&report, "refusal")?,
        &kamerton_contracts::v1::ProtocolJsonValue::Null
    );
    assert!(!directory.evidence_path().exists());
    assert!(array(field(&report, "outputs")?)?.is_empty());
    assert!(array(field(&report, "inputs")?)?.is_empty());
    assert!(field(field(&report, "error")?, "reached_route").is_err());
    assert_eq!(
        field(&report, "capabilities")?,
        &kamerton_contracts::v1::ProtocolJsonValue::Null
    );
    Ok(())
}

#[test]
fn should_limit_reporter_selection_to_the_recognized_fp16_refusal() -> Result<(), Box<dyn Error>> {
    // Given: two unadmitted recipes differ in dtype versus configuration identity only.
    let fp16 = TestDirectory::new()?;
    let other = TestDirectory::new()?;
    let base = request_json("capabilities", capability_output());
    fp16.write_request(&base.replace("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"fp16\""))?;
    other
        .write_request(&base.replace("rust_educational_cpu_scalar_fp32", "unregistered_recipe"))?;
    // When: both processes fail admission without executing a substituted route.
    assert_eq!(fp16.run("capabilities")?.status.code(), Some(2));
    assert_eq!(other.run("capabilities")?.status.code(), Some(2));
    let first = json(&fs::read(fp16.report_path())?)?;
    assert!(!other.report_path().exists());
    // Then: FP16 alone names a reporter; another unoffered route creates no replacement identity.
    assert_ne!(
        field(&first, "resolved_execution")?,
        field(&first, "requested_execution")?
    );
    assert!(!fp16.evidence_path().exists() && !other.evidence_path().exists());
    Ok(())
}
