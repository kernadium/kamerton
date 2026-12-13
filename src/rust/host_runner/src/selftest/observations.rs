//! Pure retained comparison-role closure and actual-byte observations, with no numerical judge.

use super::artifacts::RetainedArtifact;
use super::fixtures::{FixtureInventory, array, field, json, text};
use kamerton_contracts::v1::{
    ArtifactContentIdentity, ArtifactContentObservation, ProtocolJsonValue,
};

/// Exact independent expected packs and authenticated tolerance references, not verdicts.
pub struct NumericalSources {
    /// Independent retained numerical output packs.
    pub expected: Vec<RetainedArtifact>,
    /// Independent authenticated tolerance bytes and their original references.
    pub tolerances: Vec<RetainedArtifact>,
}
impl NumericalSources {
    /// Loads every retained pack and tolerance for the declared graph/optimizer row.
    ///
    /// # Errors
    /// Refuses source identity or comparison-role closure.
    pub fn load(
        inventory: &FixtureInventory,
        declaration: &ProtocolJsonValue,
        optimizer: bool,
    ) -> Result<Self, String> {
        let input = json(inventory.bytes(text(field(declaration, "input_sha256")?)?)?)?;
        let mut result = Self {
            expected: Vec::new(),
            tolerances: Vec::new(),
        };
        for reference in array(field(&input, "source_case_manifests")?)? {
            let manifest = json(inventory.reference_bytes(reference)?)?;
            if optimizer {
                for index in 1..=4 {
                    for suffix in ["parameters", "optimizer_state_tensorpack"] {
                        result.expected.push(RetainedArtifact::load(
                            inventory,
                            &manifest,
                            &format!("apply{index:02}_next_{suffix}"),
                        )?);
                    }
                    result.tolerances.push(RetainedArtifact::load(
                        inventory,
                        &manifest,
                        &format!("apply{index:02}_optimizer_tolerance"),
                    )?);
                }
            } else {
                for phase in ["forward", "backward"] {
                    result.expected.push(RetainedArtifact::load(
                        inventory,
                        &manifest,
                        &format!("phase01_expected_{phase}"),
                    )?);
                    result.tolerances.push(RetainedArtifact::load(
                        inventory,
                        &manifest,
                        &format!("phase01_{phase}_tolerance"),
                    )?);
                }
            }
        }
        Ok(result)
    }

    /// Reads only the original unresolved slots when no elementary route bindings are admitted.
    /// This is not a numerical judgment or an engine qualification.
    ///
    /// # Errors
    /// Refuses absent tolerance assets, substituted content, or a different generating policy.
    pub fn unresolved_evidence(
        &self,
        declaration: &ProtocolJsonValue,
        optimizer: bool,
    ) -> Result<Vec<ProtocolJsonValue>, String> {
        kamerton_contracts::v1::validate_selftest_row_tolerance(declaration, optimizer)
            .map_err(|error| error.to_string())?;
        if self.tolerances.is_empty() {
            return Err("unbound numerical tolerance closure is empty".into());
        }
        self.tolerances
            .iter()
            .map(|asset| {
                kamerton_contracts::v1::unresolved_selftest_envelopes(
                    &asset.bytes,
                    &asset.reference,
                )
            })
            .collect()
    }

    /// Binds returned native bytes and exact physical inventories to independent expectations.
    ///
    /// # Errors
    /// Refuses missing packs or inventory mismatch; never computes a numerical verdict.
    pub fn bind(
        self,
        bytes: Vec<Vec<u8>>,
    ) -> Result<
        (
            Vec<ArtifactContentObservation>,
            Vec<ArtifactContentIdentity>,
        ),
        String,
    > {
        if self.expected.is_empty() || self.expected.len() != bytes.len() {
            return Err("expected and actual numerical output extents differ".into());
        }
        let outputs = self
            .expected
            .into_iter()
            .zip(bytes)
            .map(|(expected, observed)| {
                super::artifacts::require_inventory(&expected.bytes, &observed)?;
                Ok(ArtifactContentObservation::new(
                    ArtifactContentIdentity::of(&expected.reference),
                    observed,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Retained tolerance authentication and physical completeness are not accuracy evidence.
        Ok((
            outputs,
            self.tolerances
                .iter()
                .map(|asset| ArtifactContentIdentity::of(&asset.reference))
                .collect(),
        ))
    }
}

#[cfg(test)]
mod when_unbound_numerical_sources_are_projected_tests;
