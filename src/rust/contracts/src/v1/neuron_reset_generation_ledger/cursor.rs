use kamerton_cryptography::is_lowercase_sha256_hex;

use super::NeuronResetGenerationLedgerError;

pub(super) struct LedgerCursor<'bytes> {
    bytes: &'bytes [u8],
    offset: usize,
}

impl<'bytes> LedgerCursor<'bytes> {
    pub(super) const fn new(bytes: &'bytes [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    pub(super) fn expect(
        &mut self,
        expected: &[u8],
    ) -> Result<(), NeuronResetGenerationLedgerError> {
        if !self.bytes[self.offset..].starts_with(expected) {
            return Err(NeuronResetGenerationLedgerError::InvalidLedger);
        }
        self.offset += expected.len();
        Ok(())
    }

    pub(super) fn next_is(&self, expected: u8) -> bool {
        self.bytes.get(self.offset).copied() == Some(expected)
    }

    pub(super) fn read_sha256(&mut self) -> Result<&'bytes str, NeuronResetGenerationLedgerError> {
        self.expect(b"\"")?;
        let end = self
            .offset
            .checked_add(64)
            .ok_or(NeuronResetGenerationLedgerError::ExtentOverflow)?;
        let value = self
            .bytes
            .get(self.offset..end)
            .and_then(|value| std::str::from_utf8(value).ok())
            .filter(|value| is_lowercase_sha256_hex(value))
            .ok_or(NeuronResetGenerationLedgerError::InvalidLedger)?;
        self.offset = end;
        self.expect(b"\"")?;
        Ok(value)
    }

    pub(super) fn read_quoted_u64(
        &mut self,
        maximum: u64,
    ) -> Result<u64, NeuronResetGenerationLedgerError> {
        self.expect(b"\"")?;
        let value = self.read_decimal(maximum)?;
        self.expect(b"\"")?;
        Ok(value)
    }

    pub(super) fn read_u32(
        &mut self,
        maximum: u32,
    ) -> Result<u32, NeuronResetGenerationLedgerError> {
        let value = self.read_decimal(u64::from(maximum))?;
        u32::try_from(value).map_err(|_error| NeuronResetGenerationLedgerError::InvalidLedger)
    }

    fn read_decimal(&mut self, maximum: u64) -> Result<u64, NeuronResetGenerationLedgerError> {
        super::super::read_unsigned_decimal(self.bytes, &mut self.offset, maximum)
            .ok_or(NeuronResetGenerationLedgerError::InvalidLedger)
    }

    pub(super) fn finish(self) -> Result<(), NeuronResetGenerationLedgerError> {
        if self.offset == self.bytes.len() {
            Ok(())
        } else {
            Err(NeuronResetGenerationLedgerError::InvalidLedger)
        }
    }
}
