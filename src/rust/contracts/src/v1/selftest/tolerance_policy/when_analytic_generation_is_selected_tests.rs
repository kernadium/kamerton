//! Current policy representation controls, independent of any stored expected answer.

use super::validate;
use rstest::rstest;

#[test]
fn should_select_current_tolerance_semantics_when_the_installed_judge_is_read()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the actual compiled current judging policy.
    let active = include_bytes!("../../../../../../../spec/decisions/TOL-001.json");
    // When: the reader selects the declared current semantic decision.
    let observed = validate(active);
    // Then: the active decision satisfies the exact identifier and revision contract.
    assert!(observed.is_ok());
    Ok(())
}

#[rstest]
#[case::wrong_decision(br#"{"decision_id":"OTHER-001","revision":1}"#.as_slice())]
#[case::zero_revision(br#"{"decision_id":"TOL-001","revision":0}"#.as_slice())]
#[case::negative_revision(br#"{"decision_id":"TOL-001","revision":-1}"#.as_slice())]
#[case::next_integer_revision(br#"{"decision_id":"TOL-001","revision":2}"#.as_slice())]
#[case::fractional_revision(br#"{"decision_id":"TOL-001","revision":1.0}"#.as_slice())]
#[case::multi_digit_revision(br#"{"decision_id":"TOL-001","revision":10}"#.as_slice())]
#[case::wrong_revision_type(br#"{"decision_id":"TOL-001","revision":"1"}"#.as_slice())]
#[case::missing_revision(br#"{"decision_id":"TOL-001"}"#.as_slice())]
#[case::malformed(br#"not-json"#.as_slice())]
fn should_refuse_invalid_policy_when_current_tolerance_semantics_are_required(
    #[case] bytes: &[u8],
) {
    // Given: one independent identity, revision, type or representation defect.
    // When: the same current policy reader validates those bytes.
    let observed = validate(bytes);
    // Then: neither an unsupported revision nor malformed policy data is admitted.
    let failure = observed.err().map(|error| error.to_string());
    assert!(
        failure
            .as_ref()
            .is_some_and(|message| message.contains("Why:")
                && message.contains("Fix:")
                && message.contains("Non-waivable:"))
    );
}
