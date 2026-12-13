//! Native instrumentation of the real buffer/export bodies; wasm32 checks stay separate.

use super::*;
use kamerton_runner_support::memory_envelope::decode_result;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn result_bytes(byte_count: usize) -> Vec<u8> {
    EXCHANGE.with_borrow(|exchange| {
        assert_eq!(byte_count, exchange.result.len());
        assert_eq!(kamerton_result_pointer(), exchange.result.as_ptr());
        exchange.result.clone()
    })
}

#[test]
fn should_execute_the_selected_engine_when_the_actual_exports_are_called() -> Result<()> {
    // Given: a fresh thread-local exchange, staged through its real allocation export.
    EXCHANGE.with_borrow_mut(|exchange| exchange.session = None);
    let pointer = kamerton_request_buffer(3);
    assert!(!pointer.is_null());
    EXCHANGE.with_borrow_mut(|exchange| {
        assert_eq!(pointer, exchange.request.as_mut_ptr());
        assert_eq!(exchange.request, [0, 0, 0]);
        // Only the owned Rust buffer is written; no host pointer is dereferenced.
        exchange.request.copy_from_slice(b"bad");
    });
    // When: the real selected engine refuses a malformed request envelope.
    let expected = crate::execute_envelope(b"bad");
    let actual = result_bytes(kamerton_execute());
    // Then: bytes and exit classification are preserved, and width is the selected owner.
    assert_eq!(actual, expected);
    assert_eq!(decode_result(&actual)?.exit_code(), 4);
    assert_eq!(kamerton_physical_lanes(), crate::physical_lanes());
    assert!(kamerton_physical_lanes() >= 1);
    Ok(())
}

#[test]
fn should_preserve_refusals_when_session_exports_have_no_admitted_owner() -> Result<()> {
    // Given: no resident owner and a malformed staged envelope.
    EXCHANGE.with_borrow_mut(|exchange| exchange.session = None);
    assert!(!kamerton_request_buffer(1).is_null());
    // When: each actual session entry is called, rather than a mock dispatcher.
    let created = result_bytes(kamerton_session_create());
    let advanced = result_bytes(kamerton_session_advance(1));
    let captured = result_bytes(kamerton_session_snapshot());
    // Then: malformed input stays format-class, missing state stays failed, count stays zero.
    assert_eq!(decode_result(&created)?.exit_code(), 4);
    assert_eq!(decode_result(&advanced)?.exit_code(), 2);
    assert_eq!(
        decode_result(&result_bytes(kamerton_session_step_batch()))?.exit_code(),
        2
    );
    assert_eq!(decode_result(&captured)?.exit_code(), 2);
    assert_eq!(kamerton_session_completed_steps(), 0);
    Ok(())
}

#[test]
fn should_keep_the_owned_slot_usable_when_a_request_cannot_be_reserved() {
    // Given: a request extent that cannot fit a Vec allocation.
    // When: the actual export attempts to reserve it.
    assert!(kamerton_request_buffer(usize::MAX).is_null());
    // Then: a later small request still receives a zeroed owned buffer.
    assert!(!kamerton_request_buffer(2).is_null());
    EXCHANGE.with_borrow(|exchange| assert_eq!(exchange.request, [0, 0]));
}

#[test]
fn should_encode_success_and_failure_without_changing_the_selected_exit_code() -> Result<()> {
    // Given: the same outcome encoder used by all resident exports.
    // When: a successful value and an actual classified refusal pass through it.
    let success = encode_outcome(
        Ok::<_, kamerton_runner_support::memory::MemoryRefusal>(7u8),
        |value| encode(0, &[("value", &[value])]),
    );
    let failure = encode_outcome(Err::<u8, _>(absent_session()), |_| Vec::new());
    // Then: both real envelope layouts decode and their statuses remain distinct.
    assert_eq!(decode_result(&success)?.exit_code(), 0);
    assert_eq!(decode_result(&failure)?.exit_code(), 2);
    Ok(())
}
