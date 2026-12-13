//! Shared exit projection preserves classifications without selecting an engine decision.

use super::*;
use rstest::rstest;

#[rstest]
#[case::success(Ok(0), 0)]
#[case::operation_failed(Ok(1), 1)]
#[case::usage(Ok(2), 2)]
#[case::nonfinite(Ok(3), 3)]
#[case::io(Ok(4), 4)]
#[case::capability_refused(Ok(5), 5)]
#[case::negative_code(Ok(-1), 4)]
#[case::outside_byte(Ok(256), 4)]
#[case::pre_report_usage(Err(ProcessFailure::Usage), 2)]
#[case::pre_report_io(Err(ProcessFailure::IoOrFormat), 4)]
fn should_preserve_exit_when_engine_callback_has_selected_its_outcome(
    #[case] outcome: Result<i32, ProcessFailure>,
    #[case] expected: u8,
) {
    // Given: a parsed value and an independently engine-selected classification.
    // When: the shared projector invokes only the supplied callback.
    let observed = process_invocation_exit(Ok(outcome), |outcome| *outcome);
    // Then: no classification, fallback or admitted route is inferred from the report code.
    assert_eq!(observed, expected);
}

#[test]
fn should_not_invoke_engine_when_shell_free_invocation_is_invalid() {
    // Given: an invocation rejected before any engine callback can run.
    let invocation: Result<(), InvocationError> = Err(InvocationError);
    let callback_reached = std::cell::Cell::new(false);
    // When: the process-level classifier handles that pre-report refusal.
    let observed = process_invocation_exit(invocation, |_| {
        callback_reached.set(true);
        Ok(0)
    });
    // Then: only the unchanged usage exit is produced, without a reached engine route.
    assert_eq!(observed, 2);
    assert!(!callback_reached.get());
}
