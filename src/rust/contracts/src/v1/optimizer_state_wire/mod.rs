//! Bounded byte cursor for the closed optimizer-state JSON wire grammars.

use kamerton_cryptography::is_lowercase_sha256_hex;

use super::read_unsigned_decimal;

#[cfg(test)]
mod when_optimizer_state_wire_cursor_is_read_tests;

/// Lexical refusal from the closed optimizer-state wire cursor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OptimizerStateWireLexicalError;

/// Bounded byte cursor over UTF-8 closed optimizer-state wire bytes.
pub struct OptimizerStateWireCursor<'bytes> {
    bytes: &'bytes [u8],
    offset: usize,
}

impl<'bytes> OptimizerStateWireCursor<'bytes> {
    /// Creates a cursor after verifying the wire slice is valid UTF-8.
    /// # Errors
    /// Returns [`OptimizerStateWireLexicalError`] on invalid UTF-8.
    pub fn new(bytes: &'bytes [u8]) -> Result<Self, OptimizerStateWireLexicalError> {
        std::str::from_utf8(bytes).map_err(|_| OptimizerStateWireLexicalError)?;
        Ok(Self { bytes, offset: 0 })
    }

    /// Consumes `expected` at the current offset.
    /// # Errors
    /// Returns [`OptimizerStateWireLexicalError`] if the prefix does not match.
    pub fn expect(&mut self, expected: &[u8]) -> Result<(), OptimizerStateWireLexicalError> {
        if !self.remaining().starts_with(expected) {
            return Err(OptimizerStateWireLexicalError);
        }
        self.offset += expected.len();
        Ok(())
    }

    /// Reports whether the next unread byte equals `expected`.
    #[must_use]
    pub fn next_is(&self, expected: u8) -> bool {
        self.bytes.get(self.offset).copied() == Some(expected)
    }

    /// Reads one quoted printable ASCII string without backslash escapes.
    /// # Errors
    /// Returns [`OptimizerStateWireLexicalError`] on missing quotes, non-ASCII, control, or `\`.
    pub fn read_ascii_string(&mut self) -> Result<&'bytes str, OptimizerStateWireLexicalError> {
        self.expect(b"\"")?;
        let start = self.offset;
        while let Some(byte) = self.bytes.get(self.offset).copied() {
            if byte == b'"' {
                let value = std::str::from_utf8(&self.bytes[start..self.offset])
                    .map_err(|_| OptimizerStateWireLexicalError)?;
                self.offset += 1;
                return Ok(value);
            }
            if !(0x20..=0x7e).contains(&byte) || byte == b'\\' {
                return Err(OptimizerStateWireLexicalError);
            }
            self.offset += 1;
        }
        Err(OptimizerStateWireLexicalError)
    }

    /// Reads one quoted lowercase 64-hex-digit SHA-256 digest.
    /// # Errors
    /// Returns [`OptimizerStateWireLexicalError`] on invalid digest syntax.
    pub fn read_sha256(&mut self) -> Result<&'bytes str, OptimizerStateWireLexicalError> {
        let value = self.read_ascii_string()?;
        if !is_lowercase_sha256_hex(value) {
            return Err(OptimizerStateWireLexicalError);
        }
        Ok(value)
    }

    /// Reads one flat `{...}` object slice up to the first closing brace.
    /// # Errors
    /// Returns [`OptimizerStateWireLexicalError`] if `{` or `}` is absent.
    pub fn read_flat_object(&mut self) -> Result<&'bytes [u8], OptimizerStateWireLexicalError> {
        let start = self.offset;
        self.expect(b"{")?;
        let count = self
            .remaining()
            .iter()
            .position(|byte| *byte == b'}')
            .ok_or(OptimizerStateWireLexicalError)?;
        self.offset += count + 1;
        Ok(&self.bytes[start..self.offset])
    }

    /// Reads one quoted unsigned decimal `u64` bounded by `maximum` and optional positivity.
    /// # Errors
    /// Returns [`OptimizerStateWireLexicalError`] on invalid quotes, decimal syntax, bound overflow, or zero when `positive`.
    pub fn read_quoted_u64(
        &mut self,
        maximum: u64,
        positive: bool,
    ) -> Result<u64, OptimizerStateWireLexicalError> {
        self.expect(b"\"")?;
        let value = self.read_decimal(maximum)?;
        self.expect(b"\"")?;
        if positive && value == 0 {
            return Err(OptimizerStateWireLexicalError);
        }
        Ok(value)
    }

    /// Reads one unquoted unsigned decimal `u32` bounded by `maximum`.
    /// # Errors
    /// Returns [`OptimizerStateWireLexicalError`] on invalid decimal syntax or bound overflow.
    pub fn read_u32(&mut self, maximum: u32) -> Result<u32, OptimizerStateWireLexicalError> {
        let value = self.read_decimal(u64::from(maximum))?;
        u32::try_from(value).map_err(|_| OptimizerStateWireLexicalError)
    }

    /// Verifies that no trailing bytes remain unread.
    /// # Errors
    /// Returns [`OptimizerStateWireLexicalError`] when any unread byte remains.
    pub fn finish(self) -> Result<(), OptimizerStateWireLexicalError> {
        if self.offset == self.bytes.len() {
            Ok(())
        } else {
            Err(OptimizerStateWireLexicalError)
        }
    }

    fn read_decimal(&mut self, maximum: u64) -> Result<u64, OptimizerStateWireLexicalError> {
        read_unsigned_decimal(self.bytes, &mut self.offset, maximum)
            .ok_or(OptimizerStateWireLexicalError)
    }

    fn remaining(&self) -> &'bytes [u8] {
        &self.bytes[self.offset..]
    }
}
