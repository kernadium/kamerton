//! Burn-owned fixture admission over shared read-only byte authentication.

use kamerton_contracts::v1::ProtocolJsonValue;
#[cfg(any(feature = "cpu", feature = "rocm"))]
use kamerton_host_runner::selftest::fixtures::golden_bytes_for_document;
use kamerton_host_runner::selftest::fixtures::load_retained_suite;
use kamerton_runner_support::RetainedCas;

pub(super) use kamerton_runner_support::{
    retained_array as array, retained_field as field, retained_json as json, retained_text as text,
};

pub(super) struct FixtureInventory {
    pub(super) document: ProtocolJsonValue,
    pub(super) execution: kamerton_contracts::v1::ExecutionConfiguration,
    pub(super) artifacts: RetainedCas,
}

impl FixtureInventory {
    #[cfg(test)]
    pub(super) fn load() -> Result<Self, String> {
        let execution = super::execution::offerings()
            .into_iter()
            .next()
            .ok_or("Burn selftest test fixture has no compiled route")?;
        Self::load_for_execution(execution)
    }

    pub(super) fn load_for_execution(
        execution: kamerton_contracts::v1::ExecutionConfiguration,
    ) -> Result<Self, String> {
        super::declared_selftest::selected_roster(&execution)?;
        let document = super::declared_selftest::inventory()?;
        // Burn, not the byte store, authenticates its actual finite route declaration.
        super::declared_selftest::build_owned_roster()?;
        let artifacts = load_retained_suite(&document)?;
        Ok(Self {
            document,
            execution,
            artifacts,
        })
    }

    pub(super) fn bytes(&self, digest: &str) -> Result<&[u8], String> {
        self.artifacts.bytes(digest)
    }

    pub(super) fn reference_bytes(&self, reference: &ProtocolJsonValue) -> Result<&[u8], String> {
        self.artifacts.reference_bytes(reference)
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(super) fn golden_bytes(&self, reference: &ProtocolJsonValue) -> Result<Vec<u8>, String> {
        golden_bytes_for_document(&self.document, reference)
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(super) fn route_row(&self, purpose: &str) -> Result<ProtocolJsonValue, String> {
        let roster = json(&super::declared_selftest::selected_roster(&self.execution)?)?;
        let matching = array(&roster)?
            .iter()
            .filter(|row| {
                field(row, "purpose")
                    .and_then(text)
                    .is_ok_and(|actual| actual == purpose)
            })
            .collect::<Vec<_>>();
        if matching.len() != 1 {
            return Err("Burn applicable route fixture is absent or duplicated".into());
        }
        Ok(matching[0].clone())
    }
}
