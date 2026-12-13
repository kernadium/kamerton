//! Current build-consumed inventory, semantic generation admission and exact retained CAS bytes.

use kamerton_contracts::v1::{
    ExecutionConfiguration, ProtocolJsonValue, canonicalize_protocol_json, expand_selftest_roster,
};
use kamerton_runner_support::{
    RetainedCas, answer_directory, read_retained_cas_reference, read_retained_manifest,
};
pub use kamerton_runner_support::{
    retained_array as array, retained_field as field, retained_json as json, retained_text as text,
};
use std::path::{Path, PathBuf};

/// Current shared inventory embedded by the build; inner references authenticate runtime payloads.
pub const INVENTORY: &[u8] = kamerton_contracts::v1::SELFTEST_BUILD_INVENTORY;

/// Authenticated shared source inventory plus an explicitly supplied engine route denominator.
pub struct FixtureInventory {
    /// Exact selected inventory value; no expected answer is regenerated.
    pub document: ProtocolJsonValue,
    pub(super) artifacts: RetainedCas,
    roster: Vec<u8>,
}

impl FixtureInventory {
    /// Authenticates every retained source before expanding the explicitly supplied routes.
    ///
    /// # Errors
    /// Refuses malformed declarations, incompatible consumed meanings or invalid manifest/CAS closure.
    pub fn load(engine: &str, executions: &[ExecutionConfiguration]) -> Result<Self, String> {
        let document = kamerton_runner_support::read_selftest_inventory(INVENTORY, engine)?;
        let artifacts = load_retained_suite(&document)?;
        let roster =
            expand_selftest_roster(&document, executions).map_err(|error| error.to_string())?;
        Ok(Self {
            document,
            artifacts,
            roster,
        })
    }

    /// Borrows the exact canonical full declared roster.
    #[must_use]
    pub fn roster(&self) -> &[u8] {
        &self.roster
    }

    /// Borrows one independently authenticated CAS member.
    ///
    /// # Errors
    /// Refuses absent retained identities.
    pub fn bytes(&self, digest: &str) -> Result<&[u8], String> {
        self.artifacts.bytes(digest)
    }

    /// Borrows one exact retained inventory artifact reference.
    ///
    /// # Errors
    /// Refuses reference/CAS identity mismatch.
    pub fn reference_bytes(&self, reference: &ProtocolJsonValue) -> Result<&[u8], String> {
        self.artifacts.reference_bytes(reference)
    }

    /// Returns complete declared rows for an explicit purpose, without choosing a route.
    ///
    /// # Errors
    /// Refuses malformed rows.
    pub fn route_rows(&self, purpose: &str) -> Result<Vec<ProtocolJsonValue>, String> {
        Ok(array(&json(&self.roster)?)?
            .iter()
            .filter(|row| {
                field(row, "purpose")
                    .and_then(text)
                    .is_ok_and(|actual| actual == purpose)
            })
            .cloned()
            .collect())
    }

    /// Selects the authenticated common and supplied-route rows, without executing them.
    ///
    /// # Errors
    /// Refuses a foreign route or incomplete authenticated common/template closure.
    pub fn applicable_rows(
        &self,
        execution: &ExecutionConfiguration,
    ) -> Result<Vec<ProtocolJsonValue>, String> {
        let route = canonicalize_protocol_json(&execution.to_protocol_json())
            .map_err(|error| error.to_string())?;
        let mut rows = Vec::new();
        for row in array(&json(&self.roster)?)? {
            let comparison = field(row, "comparison")?;
            if text(field(comparison, "kind")?)? == "exact_bytes"
                || canonicalize_protocol_json(field(comparison, "admitted_route")?)
                    .map_err(|error| error.to_string())?
                    == route
            {
                rows.push(row.clone());
            }
        }
        let common_count = array(field(&self.document, "common_rows")?)?.len();
        let route_count = array(field(&self.document, "route_templates")?)?
            .iter()
            .filter(|template| {
                field(template, "numeric_mode")
                    .and_then(text)
                    .is_ok_and(|mode| mode == execution.compute_dtype())
            })
            .count();
        if route_count == 0 || rows.len() != common_count + route_count {
            return Err(format!(
                "{} selected authenticated row closure differs",
                execution.engine_id()
            ));
        }
        Ok(rows)
    }
}

fn retained_suite_root(
    document: &ProtocolJsonValue,
) -> Result<(PathBuf, &'static str, &ProtocolJsonValue), String> {
    const RELATIVE: &str = "docs/evidence/goldens/v1";
    let retained = field(document, "retained_suite")?;
    if text(field(retained, "root")?)? != RELATIVE {
        return Err("retained fixture suite root differs".into());
    }
    Ok((
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."),
        RELATIVE,
        retained,
    ))
}

/// Verifies `retained_suite` root and manifest and loads the shared selftest CAS directory.
///
/// # Errors
/// Refuses malformed `retained_suite` declarations, manifest mismatches, or invalid CAS payloads.
pub fn load_retained_suite(document: &ProtocolJsonValue) -> Result<RetainedCas, String> {
    let (repository, relative, retained) = retained_suite_root(document)?;
    read_retained_manifest(&repository, relative, field(retained, "manifest")?)?;
    RetainedCas::load(
        &repository.join("tests/conformance/selftest-fixtures"),
        array(field(document, "artifacts")?)?,
    )
}

/// Authenticates `retained_suite` in `document` and reads one golden-suite reference.
///
/// # Errors
/// Refuses suite root mismatches, escaped paths, or byte/digest mismatches.
pub fn golden_bytes_for_document(
    document: &ProtocolJsonValue,
    reference: &ProtocolJsonValue,
) -> Result<Vec<u8>, String> {
    let (repository, relative, _) = retained_suite_root(document)?;
    read_retained_cas_reference(&answer_directory(&repository, relative)?, reference)
}
