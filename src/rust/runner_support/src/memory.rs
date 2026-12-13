//! Platform-neutral memory results and exact declared-output validation.

use crate::ProcessFailure;
use kamerton_contracts::v1::EngineRequest;

/// One declared output, returned in request declaration order.
#[derive(Debug)]
pub struct MemoryOutput {
    name: Box<str>,
    bytes: Vec<u8>,
}

impl MemoryOutput {
    /// Returns the declared output role.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the exact output bytes the process route would publish for this role.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// The process route's exit classification and explanation for one in-memory refusal.
#[derive(Debug)]
pub struct MemoryRefusal {
    exit_code: i32,
    message: Box<str>,
}

impl MemoryRefusal {
    /// Returns the exit code the process route returns for the same refusal.
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        self.exit_code
    }

    /// Returns the retained explanation.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for MemoryRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "exit code {}: {}", self.exit_code, self.message)
    }
}

impl std::error::Error for MemoryRefusal {}

/// Decodes a resident-session envelope without selecting an engine route or admitting state.
///
/// # Errors
/// Preserves the ordinary request parser's exit classification and envelope format refusal.
pub fn session_request<T>(
    bytes: &[u8],
    admit: impl FnOnce(&EngineRequest, &[(&str, &[u8])]) -> Result<T, MemoryRefusal>,
) -> Result<T, MemoryRefusal> {
    let envelope = crate::memory_envelope::decode_request(bytes)
        .map_err(|error| memory_refusal(4, error.to_string()))?;
    let document = crate::parse_process_request(envelope.request())
        .map_err(|error| memory_refusal(i32::from(error.exit_code()), "invalid session request"))?;
    admit(&document.request, envelope.inputs())
}

/// Authenticates the engine-selected session input roles under ordinary artifact laws.
///
/// # Errors
/// Refuses any supplied artifact set that fails the shared extent, digest or capture guards.
pub fn session_inputs(
    request: &EngineRequest,
    supplied: &[(&str, &[u8])],
    roles: &[&str],
) -> Result<crate::AuthenticatedInputs, MemoryRefusal> {
    crate::authenticate_memory_inputs(request, supplied, roles)
        .map_err(|_| memory_refusal(4, "session inputs do not authenticate"))
}

/// Validates the exact output roles and returns them in declaration order.
///
/// # Errors
/// Refuses missing, duplicate or extra declared output roles as I/O/format errors.
pub fn declared_outputs(
    request: &EngineRequest,
    mut members: Vec<(&str, Vec<u8>)>,
) -> Result<Vec<MemoryOutput>, MemoryRefusal> {
    let mismatch = || {
        process_refusal(
            ProcessFailure::IoOrFormat,
            "produced outputs differ from the declared outputs",
        )
    };
    if members.len() != request.expected_outputs().len() {
        return Err(mismatch());
    }
    request
        .expected_outputs()
        .iter()
        .map(|declaration| {
            let position = members
                .iter()
                .position(|(name, _)| *name == declaration.name())
                .ok_or_else(mismatch)?;
            let (name, bytes) = members.swap_remove(position);
            Ok(MemoryOutput {
                name: name.into(),
                bytes,
            })
        })
        .collect()
}

/// Constructs a platform-neutral refusal without inventing a report or producer.
#[must_use]
pub fn memory_refusal(exit_code: i32, message: impl Into<Box<str>>) -> MemoryRefusal {
    MemoryRefusal {
        exit_code,
        message: message.into(),
    }
}
fn process_refusal(failure: ProcessFailure, message: &str) -> MemoryRefusal {
    memory_refusal(i32::from(failure.exit_code()), message)
}
