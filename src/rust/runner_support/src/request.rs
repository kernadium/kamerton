//! Bounded ordinary request decoding; engine semantics and dispatch remain caller-owned.

use crate::{InvocationError, ProcessFailure, process_invocation_exit};
use kamerton_contracts::v1::{
    EngineRequest, RequestParseError, canonicalize_protocol_json, parse_json, request_schema,
};
use kamerton_cryptography::sha256_hex;
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
};

/// Largest bounded ordinary request envelope, preserving the moved rust_educational limit.
pub const MAXIMUM_REQUEST_BYTE_COUNT: usize = 16 * 1024 * 1024;

/// Reads the existing rust_educational/rust_cubecl bounded request extent without parsing or selecting a route.
/// # Errors
/// Refuses empty, oversized, shortened or extended extents and ordinary read failures.
pub fn read_bounded_request(path: &Path) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let byte_count = file.metadata()?.len();
    if byte_count == 0 || byte_count > MAXIMUM_REQUEST_BYTE_COUNT as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "request extent outside bound",
        ));
    }
    let capacity = usize::try_from(byte_count)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "request extent outside usize"))?;
    let mut bytes = Vec::with_capacity(capacity);
    file.take(MAXIMUM_REQUEST_BYTE_COUNT as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() != capacity {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "request extent changed while reading",
        ));
    }
    Ok(bytes)
}

/// Reads the unchanged rust_educational/rust_cubecl byte boundary and closed envelope, without engine admission.
/// # Errors
/// Preserves the protocol parser's existing pre-report usage versus I/O classification.
pub fn read_process_request(path: &Path) -> Result<ParsedRequestDocument, ProcessFailure> {
    let bytes = read_bounded_request(path).map_err(|_| ProcessFailure::IoOrFormat)?;
    parse_process_request(&bytes)
}

/// Parses request bytes already in memory with the process route's pre-report classification.
/// # Errors
/// Preserves the protocol parser's existing pre-report usage versus I/O classification.
pub fn parse_process_request(bytes: &[u8]) -> Result<ParsedRequestDocument, ProcessFailure> {
    parse_request_document(bytes).map_err(|error| match error.failure_class() {
        kamerton_contracts::v1::RequestParseFailureClass::IoOrFormat => ProcessFailure::IoOrFormat,
        kamerton_contracts::v1::RequestParseFailureClass::UsageOrConfiguration => {
            ProcessFailure::Usage
        }
    })
}

/// Projects one parsed invocation through the existing bounded read and closed wire parser.
/// Engine envelope admission, capture policy, reporter selection and dispatch stay in `execute`.
#[must_use]
pub fn request_process_exit<Invocation>(
    invocation: Result<Invocation, InvocationError>,
    request_path: fn(&Invocation) -> &Path,
    execute: impl FnOnce(&Invocation, ParsedRequestDocument) -> Result<i32, ProcessFailure>,
) -> u8 {
    process_invocation_exit(invocation, |invocation| {
        let document = read_process_request(request_path(invocation))?;
        execute(invocation, document)
    })
}

/// Exact decoded envelope and canonical request identity; no route or artifact has been admitted.
pub struct ParsedRequestDocument {
    /// Closed version-one request DTO.
    pub request: EngineRequest,
    /// Digest of exact RFC 8785 canonical request bytes.
    pub canonical_sha256: String,
}

/// Parses one bounded strict-JSON request into the closed version-one protocol DTO.
///
/// This operation validates only JSON syntax and the closed request-envelope schema. It does
/// not dispatch a verb, resolve an execution route, read artifacts, or publish outputs.
///
/// # Errors
/// Returns typed format or usage refusals for the bounded parser and closed envelope schema.
pub fn parse_request(bytes: &[u8]) -> Result<EngineRequest, RequestParseError> {
    parse_request_document(bytes).map(|document| document.request)
}

/// Parses the request while retaining its canonical byte identity for publication binding.
///
/// # Errors
/// Returns the same typed format or usage refusal as [`parse_request`].
pub fn parse_request_document(bytes: &[u8]) -> Result<ParsedRequestDocument, RequestParseError> {
    if bytes.is_empty() || bytes.len() > MAXIMUM_REQUEST_BYTE_COUNT {
        return Err(RequestParseError::Format(
            "request bytes must be nonempty and within the implementation bound",
        ));
    }
    let value = parse_json(bytes)?;
    let canonical = canonicalize_protocol_json(&value).map_err(|_| {
        RequestParseError::Format("request is outside the canonical protocol JSON domain")
    })?;
    let request = request_schema::parse_request_envelope(value)?;
    Ok(ParsedRequestDocument {
        request,
        canonical_sha256: sha256_hex(&canonical),
    })
}

/// Builds a minimal `selftest` request for unit tests of bound selftest reports.
#[cfg(any(test, feature = "test-support"))]
#[must_use]
pub fn private_selftest_request(
    execution: &kamerton_contracts::v1::ExecutionConfiguration,
) -> EngineRequest {
    EngineRequest::new(kamerton_contracts::v1::EngineRequestValues {
        contract_id: "kamerton:engine_protocol:1.0".into(),
        request_id: "private-selftest".into(),
        verb: "selftest".into(),
        output_directory: "outputs".into(),
        requested_execution: execution.clone(),
        allow_substitution: false,
        configuration: kamerton_contracts::v1::snapshot_json::object(vec![]),
        inputs: Box::new([]),
        expected_outputs: Box::new([]),
    })
}

#[cfg(test)]
mod when_bounded_request_is_read_tests;
