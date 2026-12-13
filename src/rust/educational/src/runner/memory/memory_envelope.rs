//! Educational engine entry through the Rust-family byte transport.

pub use kamerton_runner_support::memory_envelope::{
    Entries, EnvelopeError, MAGIC, MESSAGE_ENTRY, REQUEST_ENTRY, RequestEnvelope, ResultEnvelope,
    decode_request, decode_result, encode_request, encode_result,
};

/// Runs the educational engine through the versioned platform-neutral byte transport.
#[must_use]
pub fn execute_envelope(bytes: &[u8]) -> Vec<u8> {
    kamerton_runner_support::memory_envelope::execute_envelope(bytes, super::execute_in_memory)
}
