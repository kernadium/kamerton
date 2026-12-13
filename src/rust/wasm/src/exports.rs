//! WebAssembly byte-buffer exchanges and resident training-session exports.
//!
//! The host writes the request envelope into the buffer [`kamerton_request_buffer`] returns,
//! calls [`kamerton_execute`], which returns the result byte count, and reads that many bytes at
//! [`kamerton_result_pointer`]. Both buffers stay owned here; no export dereferences a host
//! pointer. A wasm32 instance is single-threaded, so one exchange slot serves every call; any
//! call may grow linear memory, so the host re-reads `memory.buffer` after each one.
//! `#[unsafe(no_mangle)]` is this package's only unsafe-attribute use (see Cargo.toml).

use std::cell::RefCell;

/// The staged request envelope and the most recent result envelope.
struct Exchange {
    request: Vec<u8>,
    result: Vec<u8>,
    session: Option<crate::MemoryTrainingSession>,
}

thread_local! {
    static EXCHANGE: RefCell<Exchange> = const {
        RefCell::new(Exchange {
            request: Vec::new(),
            result: Vec::new(),
            session: None,
        })
    };
}

/// Returns the address of a zeroed request buffer of `byte_count` bytes, or null when that
/// many bytes cannot be reserved.
#[unsafe(no_mangle)]
pub extern "C" fn kamerton_request_buffer(byte_count: usize) -> *mut u8 {
    EXCHANGE.with_borrow_mut(|exchange| {
        exchange.request.clear();
        if exchange.request.try_reserve_exact(byte_count).is_err() {
            return std::ptr::null_mut();
        }
        exchange.request.resize(byte_count, 0);
        exchange.request.as_mut_ptr()
    })
}

/// Executes the staged request envelope and returns the result envelope's byte count.
#[unsafe(no_mangle)]
pub extern "C" fn kamerton_execute() -> usize {
    EXCHANGE.with_borrow_mut(|exchange| {
        exchange.result = crate::execute_envelope(&exchange.request);
        exchange.result.len()
    })
}

/// Returns the address of the most recent result envelope.
#[unsafe(no_mangle)]
pub extern "C" fn kamerton_result_pointer() -> *const u8 {
    EXCHANGE.with_borrow(|exchange| exchange.result.as_ptr())
}

/// Returns actual physical arithmetic width; one explicitly means scalar, not SIMD.
#[unsafe(no_mangle)]
pub extern "C" fn kamerton_physical_lanes() -> usize {
    crate::physical_lanes()
}

/// Creates an owned session from the staged ordinary initial train-step request.
#[unsafe(no_mangle)]
pub extern "C" fn kamerton_session_create() -> usize {
    EXCHANGE.with_borrow_mut(|exchange| {
        let result = crate::MemoryTrainingSession::from_envelope(&exchange.request);
        exchange.result = encode_outcome(result, |session| {
            exchange.session = Some(session);
            encode(0, &[])
        });
        exchange.result.len()
    })
}

/// Advances resident training owners and returns a scalar loss envelope.
#[unsafe(no_mangle)]
pub extern "C" fn kamerton_session_advance(steps: usize) -> usize {
    step(|session, _| session.advance(steps))
}

/// Executes one staged input/target pair against the existing session.
#[unsafe(no_mangle)]
pub extern "C" fn kamerton_session_step_batch() -> usize {
    step(crate::MemoryTrainingSession::step_batch)
}

fn step(
    run: impl FnOnce(
        &mut crate::MemoryTrainingSession,
        &[u8],
    ) -> Result<f32, kamerton_runner_support::memory::MemoryRefusal>,
) -> usize {
    EXCHANGE.with_borrow_mut(|exchange| {
        let result = exchange
            .session
            .as_mut()
            .ok_or_else(absent_session)
            .and_then(|session| run(session, &exchange.request));
        exchange.result =
            encode_outcome(result, |loss| encode(0, &[("loss", &loss.to_le_bytes())]));
        exchange.result.len()
    })
}

/// Captures final artifacts on an explicit save, without surrendering the resident owners.
#[unsafe(no_mangle)]
pub extern "C" fn kamerton_session_snapshot() -> usize {
    EXCHANGE.with_borrow_mut(|exchange| {
        let result = exchange
            .session
            .as_ref()
            .ok_or_else(absent_session)
            .and_then(crate::MemoryTrainingSession::snapshot);
        exchange.result = encode_outcome(result, |members| {
            encode(
                0,
                &members
                    .iter()
                    .map(|(name, bytes)| (*name, bytes.as_slice()))
                    .collect::<Vec<_>>(),
            )
        });
        exchange.result.len()
    })
}

/// Returns actual completed updates, including a successful prefix before a chunk failure.
#[unsafe(no_mangle)]
pub extern "C" fn kamerton_session_completed_steps() -> u64 {
    EXCHANGE.with_borrow(|exchange| {
        exchange
            .session
            .as_ref()
            .map_or(0, crate::MemoryTrainingSession::completed_steps)
    })
}

fn encode(code: i32, entries: &[(&str, &[u8])]) -> Vec<u8> {
    kamerton_runner_support::memory_envelope::encode_result(code, entries).unwrap_or_default()
}

fn absent_session() -> kamerton_runner_support::memory::MemoryRefusal {
    kamerton_runner_support::memory::memory_refusal(2, "session absent")
}

fn encode_outcome<T>(
    result: Result<T, kamerton_runner_support::memory::MemoryRefusal>,
    success: impl FnOnce(T) -> Vec<u8>,
) -> Vec<u8> {
    match result {
        Ok(value) => success(value),
        Err(error) => encode(
            error.exit_code(),
            &[("message", error.message().as_bytes())],
        ),
    }
}

#[cfg(test)]
#[path = "when_exports_are_called_tests.rs"]
mod when_exports_are_called_tests;
