//! Read-only authentication of the build-owned shared fixture CAS and retained suite.

use kamerton_contracts::v1::{
    ExecutionConfiguration, ProtocolJsonValue, canonicalize_protocol_json,
};
#[cfg(test)]
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::selftest::fixtures::{golden_bytes_for_document, load_retained_suite};
use kamerton_runner_support::RetainedCas;

use super::operation_failure::OperationFailure;

pub(super) struct FixtureInventory {
    pub(super) document: ProtocolJsonValue,
    pub(super) original_tolerance_decision: ProtocolJsonValue,
    artifacts: RetainedCas,
}

impl FixtureInventory {
    pub(super) fn load() -> Result<Self, OperationFailure> {
        let document = super::declared_selftest::inventory().map_err(OperationFailure::io)?;
        // Expansion authenticates the complete common/template/route denominator first.
        super::declared_selftest::roster().map_err(OperationFailure::io)?;
        // Roster expansion has authenticated every template's original asset-generation policy,
        // independently of the installed current judging policy. Retain that validated identity.
        let template = array(field(&document, "route_templates")?)?
            .first()
            .ok_or_else(|| OperationFailure::io("authenticated route template is absent"))?;
        let comparison = array(field(
            field(field(template, "row")?, "comparison")?,
            "comparisons",
        )?)?
        .first()
        .ok_or_else(|| OperationFailure::io("authenticated template comparison is absent"))?;
        let original_tolerance_decision = field(comparison, "tolerance_decision")?.clone();
        let artifacts = load_retained_suite(&document).map_err(OperationFailure::io)?;
        Ok(Self {
            document,
            original_tolerance_decision,
            artifacts,
        })
    }

    pub(super) fn artifacts(&self) -> &RetainedCas {
        &self.artifacts
    }

    pub(super) fn bytes(&self, digest: &str) -> Result<&[u8], OperationFailure> {
        self.artifacts.bytes(digest).map_err(OperationFailure::io)
    }

    pub(super) fn reference_bytes(
        &self,
        reference: &ProtocolJsonValue,
    ) -> Result<&[u8], OperationFailure> {
        self.artifacts
            .reference_bytes(reference)
            .map_err(OperationFailure::io)
    }

    pub(super) fn golden_bytes(
        &self,
        reference: &ProtocolJsonValue,
    ) -> Result<Vec<u8>, OperationFailure> {
        golden_bytes_for_document(&self.document, reference).map_err(OperationFailure::io)
    }

    #[cfg(test)]
    pub(super) fn route_row(
        &self,
        purpose: &str,
        execution: &ExecutionConfiguration,
    ) -> Result<ProtocolJsonValue, OperationFailure> {
        let route = canonicalize_protocol_json(&execution.to_protocol_json())
            .map_err(OperationFailure::io)?;
        let identity = format!("{purpose}__{}", sha256_hex(&route));
        let roster = json(&super::declared_selftest::roster().map_err(OperationFailure::io)?)?;
        let matching = array(&roster)?
            .iter()
            .filter(|row| {
                field(row, "fixture_id")
                    .and_then(text)
                    .is_ok_and(|actual| actual == identity)
            })
            .collect::<Vec<_>>();
        if matching.len() != 1 {
            return Err(OperationFailure::io(
                "applicable route row is absent or duplicated",
            ));
        }
        Ok(matching[0].clone())
    }

    /// Selects the exact four common plus two route rows, preserving full roster order.
    pub(super) fn applicable_rows(
        &self,
        execution: &ExecutionConfiguration,
    ) -> Result<Vec<ProtocolJsonValue>, OperationFailure> {
        let roster = json(&super::declared_selftest::roster().map_err(OperationFailure::io)?)?;
        let route = canonicalize_protocol_json(&execution.to_protocol_json())
            .map_err(OperationFailure::io)?;
        let mut selected = Vec::new();
        for row in array(&roster)? {
            let comparison = field(row, "comparison")?;
            if text(field(comparison, "kind")?)? == "exact_bytes"
                || canonicalize_protocol_json(field(comparison, "admitted_route")?)
                    .map_err(OperationFailure::io)?
                    == route
            {
                selected.push(row.clone());
            }
        }
        if selected.len() != 6 {
            return Err(OperationFailure::io(
                "applicable selftest row closure differs",
            ));
        }
        Ok(selected)
    }
}

pub(super) fn json(bytes: &[u8]) -> Result<ProtocolJsonValue, OperationFailure> {
    kamerton_runner_support::retained_json(bytes).map_err(OperationFailure::io)
}

pub(super) fn field<'value>(
    value: &'value ProtocolJsonValue,
    name: &str,
) -> Result<&'value ProtocolJsonValue, OperationFailure> {
    kamerton_runner_support::retained_field(value, name).map_err(OperationFailure::io)
}

pub(super) fn text(value: &ProtocolJsonValue) -> Result<&str, OperationFailure> {
    kamerton_runner_support::retained_text(value).map_err(OperationFailure::io)
}

pub(super) fn array(value: &ProtocolJsonValue) -> Result<&[ProtocolJsonValue], OperationFailure> {
    kamerton_runner_support::retained_array(value).map_err(OperationFailure::io)
}
