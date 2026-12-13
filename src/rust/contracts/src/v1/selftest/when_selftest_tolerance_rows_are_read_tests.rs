//! Refusals and lawful shapes of already-admitted numerical tolerance rows.

use super::*;
use rstest::rstest;

#[rstest]
#[case::missing_comparison(r#"{}"#, false, "fixture field absent")]
#[case::empty_comparisons(
    r#"{"comparison":{"comparisons":[]}}"#,
    false,
    "template array must be nonempty"
)]
#[case::empty_variants(
    r#"{"comparison":{"variants":[]}}"#,
    true,
    "template array must be nonempty"
)]
#[case::empty_steps(
    r#"{"comparison":{"variants":[{"steps":[]}]}}"#,
    true,
    "template array must be nonempty"
)]
#[case::empty_groups(
    r#"{"comparison":{"variants":[{"steps":[{"groups":[]}]}]}}"#,
    true,
    "template array must be nonempty"
)]
#[case::foreign_decision(
    r#"{"comparison":{"comparisons":[{"tolerance_decision":{"decision_id":"GRAPH-001"}}]}}"#,
    false,
    "generating tolerance decision differs"
)]
fn should_refuse_the_exact_row_fault_when_its_tolerance_decision_is_validated(
    #[case] declaration: &str,
    #[case] optimizer: bool,
    #[case] reason: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: one numerical declaration with an isolated structure or decision violation.
    let declaration = super::super::parse_json(declaration.as_bytes())?;
    // When: actual numerical-row structure and the declared decision field are validated.
    let observed = validate_row_tolerance(&declaration, optimizer);
    // Then: the exact row refusal fires for each empty traversal or foreign decision.
    assert_eq!(
        observed.err().map(|error| error.to_string()).as_deref(),
        Some(reason)
    );
    Ok(())
}

#[rstest]
#[case::graph(false)]
#[case::optimizer(true)]
fn should_admit_the_declared_tolerance_when_the_numerical_row_is_well_formed(
    #[case] optimizer: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: the tolerance decision nested in the actual graph or optimizer row shape.
    let comparisons =
        r#"{"comparisons":[{"tolerance_decision":{"decision_id":"TOL-001"}}]}"#.to_owned();
    let comparison = if optimizer {
        format!(r#"{{"variants":[{{"steps":[{{"groups":[{comparisons}]}}]}}]}}"#)
    } else {
        comparisons
    };
    let declaration =
        super::super::parse_json(format!(r#"{{"comparison":{comparison}}}"#).as_bytes())?;
    // When: the production traversal validates that actual field without returning a constant.
    let observed = validate_row_tolerance(&declaration, optimizer);
    // Then: the actual decision field is admitted for both lawful structures.
    assert!(observed.is_ok());
    Ok(())
}
