//! Controlled missing/failed witness observations for capability joins, never physical claims.
use super::*;

impl CubeClCapabilitySnapshot {
    pub(crate) fn without_storage_witnesses(mut self) -> Self {
        self.storage_witnesses = None;
        self
    }

    pub(crate) fn with_bf16_storage_observation(
        self,
        passed: Option<bool>,
    ) -> Result<Self, &'static str> {
        let mut witnesses = self
            .storage_witnesses
            .clone()
            .ok_or("storage witnesses absent")?;
        let mut changed = witnesses[0].expected_bits().to_vec();
        if passed == Some(false) {
            changed[0] ^= 1;
        }
        witnesses[0] = witnesses[0]
            .clone()
            .with_observation(passed.map(|_| changed));
        Ok(self.with_storage_witnesses(witnesses))
    }
}
