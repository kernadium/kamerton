//! Immutable exact payload images used by completed-reset proof.

/// Exact binary32 bit image plus SHA-256 of its little-endian payload bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetBinary32Payload {
    bits: Box<[u32]>,
    sha256: String,
}

impl CompletedResetBinary32Payload {
    /// Captures exact binary32 bits and their declared payload identity.
    #[must_use]
    pub fn new(bits: &[u32], sha256: impl Into<String>) -> Self {
        Self {
            bits: bits.into(),
            sha256: sha256.into(),
        }
    }

    /// Returns the immutable binary32 bit image.
    #[must_use]
    pub fn bits(&self) -> &[u32] {
        &self.bits
    }

    /// Returns the declared SHA-256 of concatenated little-endian words.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

/// Exact unsigned-byte image plus SHA-256 of those bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetBytePayload {
    bytes: Box<[u8]>,
    sha256: String,
}

impl CompletedResetBytePayload {
    /// Captures exact bytes and their declared payload identity.
    #[must_use]
    pub fn new(bytes: &[u8], sha256: impl Into<String>) -> Self {
        Self {
            bytes: bytes.into(),
            sha256: sha256.into(),
        }
    }

    /// Returns the immutable byte image.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the declared SHA-256 of the exact bytes.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}
