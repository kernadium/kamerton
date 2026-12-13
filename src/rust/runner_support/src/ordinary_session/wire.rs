//! Bounded canonical length-prefixed controls with exact embedded request-byte custody.

use super::{SessionError, SessionWorkMode};
use kamerton_contracts::v1::{
    ProtocolJsonValue, canonicalize_protocol_json, parse_json, snapshot_json::field,
};
use std::io::{Read, Write};

const MAXIMUM_SEQUENCE: u64 = (1 << 53) - 1;
const OPEN_PREFIX: &[u8] = b"{\"kind\":\"open\",\"request\":";

/// Original request bytes and immutable authenticated controls from the first frame.
pub struct Open {
    /// The exact embedded bytes, never reconstructed from the DTO.
    pub request_bytes: Vec<u8>,
    pub(super) session_id: Box<str>,
    /// Cumulative actual work allowance (forwards or training updates), including warm work.
    pub work_limit: usize,
}

impl Open {
    /// Parses an exact canonical OPEN, retaining its original embedded request slice.
    /// # Errors
    /// Refuses extra/malformed controls, noncanonical bytes, invalid nonce or unbounded work.
    pub fn parse(bytes: &[u8]) -> Result<Self, SessionError> {
        Self::parse_with_mode(bytes, SessionWorkMode::Exact)
    }

    /// Parses an OPEN control within the selected work mode's bounded allowance.
    /// # Errors
    /// Retains every canonical-byte, nonce, field and integer refusal of the default parser.
    pub fn parse_with_mode(bytes: &[u8], mode: SessionWorkMode) -> Result<Self, SessionError> {
        let value = canonical_object(bytes)?;
        exact_fields(
            &value,
            &[
                "kind",
                "request",
                "sequence",
                "session_id",
                "session_work_limit",
            ],
        )?;
        if text(&value, "kind")? != "open" || integer(&value, "sequence")? != 0 {
            return Err(SessionError::Usage);
        }
        let session_id = text(&value, "session_id")?;
        if session_id.len() != 32
            || !session_id
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(SessionError::Usage);
        }
        let work_limit = integer(&value, "session_work_limit")?;
        if !(1..=mode.maximum() as u64).contains(&work_limit) || !bytes.starts_with(OPEN_PREFIX) {
            return Err(SessionError::Usage);
        }
        let request = field(&value, "request").ok_or(SessionError::Usage)?;
        if request.object_members().is_none() {
            return Err(SessionError::Usage);
        }
        // The canonical whole frame fixes field order and lexical encoding. Use the
        // canonical member only to locate/check the slice; retain/hash the received bytes.
        let canonical = canonicalize_protocol_json(&request).map_err(|_| SessionError::Io)?;
        let end = OPEN_PREFIX
            .len()
            .checked_add(canonical.len())
            .ok_or(SessionError::Io)?;
        let raw = bytes.get(OPEN_PREFIX.len()..end).ok_or(SessionError::Io)?;
        if raw != canonical {
            return Err(SessionError::Io);
        }
        Ok(Self {
            request_bytes: raw.to_vec(),
            session_id: session_id.into_boxed_str(),
            work_limit: work_limit as usize,
        })
    }
}

/// One closed command; no per-command request, input replacement or route selection exists.
#[derive(Clone, Copy, Debug)]
pub enum Command {
    /// Protocol-only round trip with no mathematical work.
    Empty {
        /// Monotonically increasing exact control ordinal.
        sequence: u64,
    },
    /// Complete a positive bounded prefix in the already prepared engine.
    Run {
        /// Monotonically increasing exact control ordinal.
        sequence: u64,
        /// Positive requested work within the immutable cumulative allowance.
        count: usize,
    },
    /// Complete publication only after the controller half-closes its input.
    Finish {
        /// Monotonically increasing exact control ordinal.
        sequence: u64,
    },
}

impl Command {
    /// Parses the closed canonical command schema and bounded integer fields.
    /// # Errors
    /// Refuses unknown/extra fields, noncanonical JSON or out-of-domain integers.
    pub fn parse(bytes: &[u8]) -> Result<Self, SessionError> {
        Self::parse_with_mode(bytes, SessionWorkMode::Exact)
    }

    /// Parses positive session work within the selected mode's domain; remaining allowance is checked by Session.
    /// # Errors
    /// Refuses every unknown/noncanonical control and out-of-domain integer as before.
    pub fn parse_with_mode(bytes: &[u8], mode: SessionWorkMode) -> Result<Self, SessionError> {
        let value = canonical_object(bytes)?;
        let sequence = integer(&value, "sequence")?;
        if !(1..=MAXIMUM_SEQUENCE).contains(&sequence) {
            return Err(SessionError::Usage);
        }
        match text(&value, "kind")?.as_str() {
            "run" => {
                exact_fields(&value, &["kind", "sequence", "work_count"])?;
                let count = integer(&value, "work_count")?;
                if !(1..=mode.maximum() as u64).contains(&count) {
                    return Err(SessionError::Usage);
                }
                Ok(Self::Run {
                    sequence,
                    count: count as usize,
                })
            }
            "empty" => {
                exact_fields(&value, &["kind", "sequence"])?;
                Ok(Self::Empty { sequence })
            }
            "finish" => {
                exact_fields(&value, &["kind", "sequence"])?;
                Ok(Self::Finish { sequence })
            }
            _ => Err(SessionError::Usage),
        }
    }

    pub(super) const fn sequence(&self) -> u64 {
        match *self {
            Self::Empty { sequence } | Self::Run { sequence, .. } | Self::Finish { sequence } => {
                sequence
            }
        }
    }
}

/// Reads exactly one frame without scanning past an invalid prefix.
/// # Errors
/// Refuses EOF, truncation, zero/oversized lengths and I/O errors.
pub fn read_frame(input: &mut impl Read) -> Result<Vec<u8>, SessionError> {
    let mut length = [0; 4];
    input
        .read_exact(&mut length)
        .map_err(|_| SessionError::Io)?;
    let length = u32::from_be_bytes(length) as usize;
    if !(1..=crate::MAXIMUM_REQUEST_BYTE_COUNT).contains(&length) {
        return Err(SessionError::Io);
    }
    let mut bytes = vec![0; length];
    input.read_exact(&mut bytes).map_err(|_| SessionError::Io)?;
    Ok(bytes)
}

/// Writes and flushes one canonical response frame, preserving optional-field presence.
/// # Errors
/// Refuses serialization/extent errors and any partial write or flush failure.
pub fn write_frame(output: &mut impl Write, value: &ProtocolJsonValue) -> Result<(), SessionError> {
    let bytes = canonicalize_protocol_json(value).map_err(|_| SessionError::Io)?;
    if !(1..=crate::MAXIMUM_REQUEST_BYTE_COUNT).contains(&bytes.len()) {
        return Err(SessionError::Io);
    }
    let length = u32::try_from(bytes.len()).map_err(|_| SessionError::Io)?;
    output
        .write_all(&length.to_be_bytes())
        .and_then(|()| output.write_all(&bytes))
        .and_then(|()| output.flush())
        .map_err(|_| SessionError::Io)
}

pub(super) fn canonical_object(bytes: &[u8]) -> Result<ProtocolJsonValue, SessionError> {
    let value = parse_json(bytes).map_err(|_| SessionError::Io)?;
    if value.object_members().is_none()
        || canonicalize_protocol_json(&value).map_err(|_| SessionError::Io)? != bytes
    {
        return Err(SessionError::Io);
    }
    Ok(value)
}

pub(super) fn exact_fields(value: &ProtocolJsonValue, names: &[&str]) -> Result<(), SessionError> {
    if value.object_members().map(<[_]>::len) != Some(names.len())
        || names.iter().any(|name| field(value, name).is_none())
    {
        return Err(SessionError::Usage);
    }
    Ok(())
}

pub(super) fn text(value: &ProtocolJsonValue, name: &str) -> Result<String, SessionError> {
    match field(value, name) {
        Some(ProtocolJsonValue::String(text)) => Ok(text.to_string()),
        _ => Err(SessionError::Usage),
    }
}

pub(super) fn integer(value: &ProtocolJsonValue, name: &str) -> Result<u64, SessionError> {
    match field(value, name) {
        Some(ProtocolJsonValue::Number(text)) => text.parse().map_err(|_| SessionError::Usage),
        _ => Err(SessionError::Usage),
    }
}
