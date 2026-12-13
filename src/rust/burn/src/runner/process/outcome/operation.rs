//! Burn's existing typed failure taxonomy at the shared orchestration boundary.

use kamerton_host_runner::operation_error::{OperationFailure, OperationFailureClass};

pub(in crate::process) fn operation_error(
    error: impl std::error::Error + 'static,
) -> OperationFailure {
    OperationFailure {
        class: if super::has_nonfinite_cause(&error) {
            OperationFailureClass::NonFinite
        } else {
            OperationFailureClass::Failed
        },
        message: error.to_string(),
    }
}

pub(in crate::process) fn operation_failure(
    failure: OperationFailure,
) -> crate::process::parameter_authority::Failure {
    let code = match failure.class {
        OperationFailureClass::Usage => 2,
        OperationFailureClass::Io => 4,
        OperationFailureClass::NonFinite => 3,
        OperationFailureClass::Failed => 1,
        OperationFailureClass::Unimplemented => 5,
    };
    (code, failure.message)
}

#[cfg(test)]
#[test]
fn should_publish_internal_failure_when_resident_calls_do_not_complete_actual_forwards()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: successful-looking calls whose actual completion witness never advances.
    let observed = kamerton_host_runner::request_roles::forward_sequence::run_cycles(
        &mut 0_u64,
        &[0.25_f32, -0.5],
        4,
        |_, value| Ok::<_, OperationFailure>(*value),
        |completed| *completed,
    );
    // When: the real shared cycle guard detects that no forward work completed.
    let failure = observed
        .err()
        .ok_or("unchanged actual count must be refused")?;
    let (code, message) = operation_failure(failure);
    // Then: Burn preserves reached-operation failure, not usage or numerical refusal.
    assert_eq!(code, 1);
    assert_eq!(message, "resident actual forward count differs");
    Ok(())
}
