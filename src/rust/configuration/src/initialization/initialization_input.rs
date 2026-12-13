//! Authentication-first admission of the protocol-owned ordinary initialization input.

use super::ConfigurationError;
use super::admission::parse_parameter_seed;
use super::canonical_json::CanonicalCursor;
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time};

/// An explicit seed admitted from the exact containing input artifact identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AuthenticatedInitializationInput {
    parameter_seed: u64,
}

impl AuthenticatedInitializationInput {
    /// Authenticates and decodes exactly one canonical field with no configuration fallback.
    pub fn admit(
        bytes: &[u8],
        expected_byte_count: u64,
        expected_sha256: &str,
    ) -> Result<Self, ConfigurationError> {
        if bytes.len() as u64 != expected_byte_count
            || !is_lowercase_sha256_hex(expected_sha256)
            || !sha256_hex_eq_constant_time(&sha256_hex(bytes), expected_sha256)
        {
            return Err(ConfigurationError::Authentication(
                "initialization input identity differs",
            ));
        }
        let mut cursor = CanonicalCursor::new(bytes)?;
        cursor.expect(b"{\"parameter_seed\":")?;
        let parameter_seed = parse_parameter_seed(&cursor.string_value()?)?;
        cursor.expect(b"}")?;
        let canonical = format!("{{\"parameter_seed\":\"0x{parameter_seed:016x}\"}}");
        if !cursor.finished() || canonical.as_bytes() != bytes {
            return Err(ConfigurationError::Syntax(
                "initialization input is not canonical",
            ));
        }
        Ok(Self { parameter_seed })
    }

    /// Returns the exact authenticated unsigned seed.
    pub const fn parameter_seed(&self) -> u64 {
        self.parameter_seed
    }
}
