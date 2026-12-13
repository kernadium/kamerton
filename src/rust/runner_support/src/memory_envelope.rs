//! Byte envelope around the in-memory entry, for hosts that exchange one byte buffer per call.
//!
//! Request envelope: [`MAGIC`](crate::memory_envelope::MAGIC), a little-endian u32 entry count,
//! then each entry as a little-endian u32 name byte count, the UTF-8 name, a little-endian u32
//! value byte count and the value. The first entry is named
//! [`REQUEST_ENTRY`](crate::memory_envelope::REQUEST_ENTRY) and holds the protocol request JSON;
//! every other entry is one declared input role.
//!
//! Result envelope: [`MAGIC`](crate::memory_envelope::MAGIC), the little-endian i32 protocol exit
//! code, a little-endian u32 entry count and the same entry layout: the declared outputs on
//! success, or one
//! [`MESSAGE_ENTRY`](crate::memory_envelope::MESSAGE_ENTRY) holding the UTF-8 explanation on refusal.
//!
//! A WebAssembly module and a native host use the same versioned byte transport.

use kamerton_contracts::v1::{IO_OR_FORMAT_ERROR_EXIT_CODE, SUCCESS_EXIT_CODE};

/// Envelope identity. Provenance: contract between this crate and its driver; a layout change
/// changes the version suffix, so a peer of another layout refuses instead of misreading.
pub const MAGIC: [u8; 16] = *b"kamerton_wasm_v1";
/// Name of the first request entry, which carries the protocol request JSON.
pub const REQUEST_ENTRY: &str = "request";
/// Name of the single refusal entry, which carries the explanation.
pub const MESSAGE_ENTRY: &str = "message";

/// Named byte entries, borrowed from the envelope they were decoded from.
pub type Entries<'bytes> = Vec<(&'bytes str, &'bytes [u8])>;

/// The envelope bytes are outside the layout described in the module documentation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EnvelopeError(&'static str);

impl EnvelopeError {
    /// Returns the fixed explanation.
    #[must_use]
    pub const fn message(self) -> &'static str {
        self.0
    }
}

impl std::fmt::Display for EnvelopeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for EnvelopeError {}

/// One decoded request envelope: the protocol request JSON and its named input bytes.
#[derive(Debug)]
pub struct RequestEnvelope<'bytes> {
    request: &'bytes [u8],
    inputs: Entries<'bytes>,
}

impl<'bytes> RequestEnvelope<'bytes> {
    /// Returns the protocol request JSON bytes.
    #[must_use]
    pub const fn request(&self) -> &'bytes [u8] {
        self.request
    }

    /// Returns the named input bytes in envelope order.
    #[must_use]
    pub fn inputs(&self) -> &[(&'bytes str, &'bytes [u8])] {
        &self.inputs
    }
}

/// One decoded result envelope: the protocol exit code and its named entries.
#[derive(Debug)]
pub struct ResultEnvelope<'bytes> {
    exit_code: i32,
    entries: Entries<'bytes>,
}

impl<'bytes> ResultEnvelope<'bytes> {
    /// Returns the process route's exit code for this outcome.
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        self.exit_code
    }

    /// Returns the declared outputs, or the single refusal message entry.
    #[must_use]
    pub fn entries(&self) -> &[(&'bytes str, &'bytes [u8])] {
        &self.entries
    }
}

/// Executes the request in one envelope through an engine-owned callback and returns the
/// result envelope.
///
/// A malformed request envelope returns exit code 4 (I/O or format), the protocol's class for
/// unreadable input. Every other outcome carries the in-memory entry's exit classification.
#[must_use]
pub fn execute_envelope(
    request_envelope: &[u8],
    execute: impl FnOnce(
        &[u8],
        &[(&str, &[u8])],
    ) -> Result<Vec<crate::memory::MemoryOutput>, crate::memory::MemoryRefusal>,
) -> Vec<u8> {
    let encoded = match decode_request(request_envelope) {
        Ok(request) => match execute(request.request(), request.inputs()) {
            Ok(outputs) => {
                let entries = outputs
                    .iter()
                    .map(|output| (output.name(), output.bytes()))
                    .collect::<Vec<_>>();
                encode_result(SUCCESS_EXIT_CODE, &entries)
            }
            Err(refusal) => refusal_envelope(refusal.exit_code(), refusal.message()),
        },
        Err(error) => refusal_envelope(IO_OR_FORMAT_ERROR_EXIT_CODE, error.message()),
    };
    encoded.unwrap_or_else(|error| {
        refusal_envelope(IO_OR_FORMAT_ERROR_EXIT_CODE, error.message()).unwrap_or_default()
    })
}

fn refusal_envelope(exit_code: i32, message: &str) -> Result<Vec<u8>, EnvelopeError> {
    encode_result(exit_code, &[(MESSAGE_ENTRY, message.as_bytes())])
}

/// Decodes one request envelope without copying any entry.
///
/// # Errors
/// Refuses a wrong magic, a truncated or overlong layout, a non-UTF-8 name, or a first entry
/// other than [`REQUEST_ENTRY`].
pub fn decode_request(bytes: &[u8]) -> Result<RequestEnvelope<'_>, EnvelopeError> {
    let mut reader = EnvelopeReader::new(bytes)?;
    let mut entries = reader.entries()?.into_iter();
    let Some((REQUEST_ENTRY, request)) = entries.next() else {
        return Err(EnvelopeError(
            "the first envelope entry must be the request",
        ));
    };
    Ok(RequestEnvelope {
        request,
        inputs: entries.collect(),
    })
}

/// Decodes one result envelope without copying any entry.
///
/// # Errors
/// Refuses a wrong magic, a truncated or overlong layout or a non-UTF-8 name.
pub fn decode_result(bytes: &[u8]) -> Result<ResultEnvelope<'_>, EnvelopeError> {
    let mut reader = EnvelopeReader::new(bytes)?;
    let exit_code = i32::from_le_bytes(reader.array()?);
    let entries = reader.entries()?;
    Ok(ResultEnvelope { exit_code, entries })
}

/// Encodes one request envelope from the protocol request JSON and its named inputs.
///
/// # Errors
/// Refuses an entry count or byte count beyond the u32 layout.
pub fn encode_request(request: &[u8], inputs: &[(&str, &[u8])]) -> Result<Vec<u8>, EnvelopeError> {
    let mut entries = Vec::with_capacity(inputs.len() + 1);
    entries.push((REQUEST_ENTRY, request));
    entries.extend_from_slice(inputs);
    let mut bytes = MAGIC.to_vec();
    append_entries(&mut bytes, &entries)?;
    Ok(bytes)
}

/// Encodes one result envelope from an exit code and its named entries.
///
/// # Errors
/// Refuses an entry count or byte count beyond the u32 layout.
pub fn encode_result(exit_code: i32, entries: &[(&str, &[u8])]) -> Result<Vec<u8>, EnvelopeError> {
    let mut bytes = MAGIC.to_vec();
    bytes.extend_from_slice(&exit_code.to_le_bytes());
    append_entries(&mut bytes, entries)?;
    Ok(bytes)
}

fn append_entries(bytes: &mut Vec<u8>, entries: &[(&str, &[u8])]) -> Result<(), EnvelopeError> {
    append_length(bytes, entries.len())?;
    for (name, value) in entries {
        append_length(bytes, name.len())?;
        bytes.extend_from_slice(name.as_bytes());
        append_length(bytes, value.len())?;
        bytes.extend_from_slice(value);
    }
    Ok(())
}

fn append_length(bytes: &mut Vec<u8>, length: usize) -> Result<(), EnvelopeError> {
    let length =
        u32::try_from(length).map_err(|_| EnvelopeError("an envelope length exceeds u32"))?;
    bytes.extend_from_slice(&length.to_le_bytes());
    Ok(())
}

/// Bounds-checked forward reader over one envelope.
struct EnvelopeReader<'bytes> {
    remaining: &'bytes [u8],
}

impl<'bytes> EnvelopeReader<'bytes> {
    fn new(bytes: &'bytes [u8]) -> Result<Self, EnvelopeError> {
        let mut reader = Self { remaining: bytes };
        if reader.take(MAGIC.len())? != MAGIC {
            return Err(EnvelopeError("envelope identity is not kamerton_wasm_v1"));
        }
        Ok(reader)
    }

    /// Reads the counted entry list, which must end exactly at the end of the envelope.
    fn entries(&mut self) -> Result<Entries<'bytes>, EnvelopeError> {
        let count = self.length()?;
        let mut entries = Vec::new();
        for _ in 0..count {
            let name_length = self.length()?;
            let name = std::str::from_utf8(self.take(name_length)?)
                .map_err(|_| EnvelopeError("an envelope entry name is not UTF-8"))?;
            let value_length = self.length()?;
            entries.push((name, self.take(value_length)?));
        }
        if !self.remaining.is_empty() {
            return Err(EnvelopeError("bytes follow the last envelope entry"));
        }
        Ok(entries)
    }

    fn length(&mut self) -> Result<usize, EnvelopeError> {
        usize::try_from(u32::from_le_bytes(self.array()?))
            .map_err(|_| EnvelopeError("an envelope length exceeds this address space"))
    }

    fn array<const WIDTH: usize>(&mut self) -> Result<[u8; WIDTH], EnvelopeError> {
        let mut array = [0; WIDTH];
        array.copy_from_slice(self.take(WIDTH)?);
        Ok(array)
    }

    fn take(&mut self, byte_count: usize) -> Result<&'bytes [u8], EnvelopeError> {
        let (taken, remaining) = self
            .remaining
            .split_at_checked(byte_count)
            .ok_or(EnvelopeError("the envelope ends inside an entry"))?;
        self.remaining = remaining;
        Ok(taken)
    }
}
