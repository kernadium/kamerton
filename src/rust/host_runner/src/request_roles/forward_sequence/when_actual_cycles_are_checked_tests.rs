//! A planted last-only implementation cannot pass the ordinary requested-work guard.

use super::*;
use crate::operation_error::{OperationFailure, OperationFailureClass};

#[test]
fn should_execute_only_actual_prefix_when_declared_maximum_is_the_safety_bound()
-> Result<(), OperationFailure> {
    // Given: three inputs and scalar allowance at the safety bound, without a maximum-sized list.
    let work = ForwardWork::decode(
        br#"{"forward_count":2147483647,"schema":"kamerton.forward-sequence-control/v1"}"#,
        3,
        SessionWorkMode::PositivePrefix,
    )
    .map_err(OperationFailure::usage)?;
    let mut owner = (0_u64, Vec::new());
    // When: actual requested work is one forward, shorter than K and the maximum.
    run_admitted_range(
        &mut owner,
        &[10, 20, 30],
        work,
        0,
        1,
        |owner, input| {
            owner.0 += 1;
            owner.1.push(*input);
            Ok::<_, OperationFailure>(())
        },
        |owner| owner.0,
    )?;
    // Then: the real generic-loop callbacks witness only that one operation, not intended work.
    assert_eq!(owner, (1, vec![10]));
    assert_eq!(work.limit(), 2_147_483_647);
    assert!(work.permits_finish(1, 1));
    assert!(!work.permits_finish(0, 0));
    assert!(!work.permits_finish(1, 2));
    Ok(())
}

#[rstest::rstest]
#[case::empty(Vec::new(), 1)]
#[case::short(vec![0, 1], 1)]
#[case::too_long(vec![0], MAXIMUM_FORWARD_COUNT + 1)]
fn should_refuse_invalid_bounds_before_any_callback_is_called(
    #[case] batches: Vec<u8>,
    #[case] count: usize,
) {
    // Given: an impossible internal cycle plan, and callbacks that record every invocation.
    let mut owner = 0_u64;
    let completed_calls = std::cell::Cell::new(0);
    // When: the real cycle helper checks its admission invariants.
    let observed = run_cycles(
        &mut owner,
        &batches,
        count,
        |owner, input| {
            *owner += 1;
            Ok::<_, OperationFailure>(*input)
        },
        |owner| {
            completed_calls.set(completed_calls.get() + 1);
            *owner
        },
    );
    // Then: neither numerical work nor the completion callback executes, and empty input cannot panic.
    assert!(matches!(
        observed,
        Err(OperationFailure {
            class: OperationFailureClass::Failed,
            ..
        })
    ));
    assert_eq!(owner, 0);
    assert_eq!(completed_calls.get(), 0);
}

#[rstest::rstest]
fn should_require_every_actual_forward_when_equal_final_outputs_hide_a_short_loop(
    #[values(false, true)] skip_prefix: bool,
) -> Result<(), OperationFailure> {
    // Given: K=2 inputs and an owner carrying its actual completion witness, not intended count.
    let mut owner = (0_u64, 0_usize);
    // When: the planted variant executes only the last forward while returning valid cached values.
    let observed = run_cycles(
        &mut owner,
        &[0.25_f32, -0.5],
        4,
        |owner, value| {
            owner.1 += 1;
            if !skip_prefix || owner.1 == 4 {
                owner.0 += 1;
            }
            Ok::<_, OperationFailure>(*value)
        },
        |owner| owner.0,
    );
    // Then: identical final output passes only when all N actual executions completed.
    if skip_prefix {
        assert!(matches!(
            observed,
            Err(OperationFailure {
                class: OperationFailureClass::Failed,
                ..
            })
        ));
    } else {
        assert_eq!(observed?, -0.5);
        assert_eq!(owner.0, 4);
    }
    Ok(())
}

#[test]
fn should_keep_absolute_cursor_when_each_chunk_is_shorter_than_distinct_inputs()
-> Result<(), OperationFailure> {
    // Given: K=3 and a fixed admitted total of seven, with real callback/completion recording.
    let mut owner = (0_u64, Vec::new());
    let mut offset = 0;
    // When: each range begins at the absolute completed prefix, not a fresh cycle zero.
    for count in [1, 2, 1, 2, 1] {
        run_cycle_range(
            &mut owner,
            &[10, 20, 30],
            7,
            offset,
            count,
            |owner, input| {
                owner.0 += 1;
                owner.1.push(*input);
                Ok::<_, OperationFailure>(())
            },
            |owner| owner.0,
        )?;
        offset += count;
    }
    // Then: the exact ordinary seven-call order and actual count are preserved.
    assert_eq!(owner, (7, vec![10, 20, 30, 10, 20, 30, 10]));
    let before = owner.clone();
    assert!(
        run_cycle_range(
            &mut owner,
            &[10, 20, 30],
            7,
            7,
            1,
            |owner, input| {
                owner.0 += 1;
                owner.1.push(*input);
                Ok::<_, OperationFailure>(())
            },
            |owner| owner.0
        )
        .is_err()
    );
    assert_eq!(owner, before);
    Ok(())
}
