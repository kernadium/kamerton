//! Backend-free decoding of the four governed common selftest declaration rows.
//!
//! This representation is not a complete engine roster and carries no execution verdict.

use core::fmt;

use super::capabilities::require_sha256;
use super::{ENGINE_PROTOCOL_CONTRACT_ID, ProtocolJsonValue};

/// One exact current build-consumed inventory, shared by the Rust family.
pub const SELFTEST_BUILD_INVENTORY: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../tests/conformance/selftest-fixtures/manifest.json",
));

const DEFINITIONS: [(&str, &str); 4] = [
    (
        "dtype_scalar_conversion_kat",
        "kamerton:scalar_conversion_kat:1.0",
    ),
    ("initialization_kat", "kamerton:initialization:1.0"),
    ("normal_random_numbers_kat", ENGINE_PROTOCOL_CONTRACT_ID),
    ("random_permutation_kat", ENGINE_PROTOCOL_CONTRACT_ID),
];

/// A closed common fixture declaration, still requiring independent byte authentication.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CommonSelftestFixture {
    fixture_id: Box<str>,
    contract_id: Box<str>,
    input_sha256: Box<str>,
    expected_sha256: Box<str>,
}

impl CommonSelftestFixture {
    /// Identifies a common output using the selected representation, not fixture aliases.
    /// The consumer first authenticates the bytes against this declaration's retained digest.
    pub fn output_identity(
        &self,
        bytes: &[u8],
    ) -> Result<super::ArtifactContentIdentity, SelftestFixtureError> {
        let (name, contract, media) = common_output_definition(self.fixture_id())?;
        Ok(super::ArtifactContentIdentity::for_bytes(
            name, contract, media, bytes,
        ))
    }
    /// Returns the fixed common fixture identity and purpose.
    #[must_use]
    pub fn fixture_id(&self) -> &str {
        &self.fixture_id
    }

    /// Returns the applicable contract identity.
    #[must_use]
    pub fn contract_id(&self) -> &str {
        &self.contract_id
    }

    /// Returns the declared input digest; it is not evidence that bytes were loaded.
    #[must_use]
    pub fn input_sha256(&self) -> &str {
        &self.input_sha256
    }

    /// Returns the independently retained expected byte digest, not a runtime answer.
    #[must_use]
    pub fn expected_sha256(&self) -> &str {
        &self.expected_sha256
    }
}

pub(super) fn common_output_definition(
    fixture_id: &str,
) -> Result<(&'static str, &'static str, &'static str), SelftestFixtureError> {
    Ok(match fixture_id {
        "dtype_scalar_conversion_kat" => (
            "scalar_conversion",
            ENGINE_PROTOCOL_CONTRACT_ID,
            "application/octet-stream",
        ),
        "normal_random_numbers_kat" => (
            "normal_random_numbers",
            ENGINE_PROTOCOL_CONTRACT_ID,
            "application/octet-stream",
        ),
        "random_permutation_kat" => (
            "random_permutation",
            ENGINE_PROTOCOL_CONTRACT_ID,
            "application/octet-stream",
        ),
        "initialization_kat" => (
            "initial_parameters",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
        ),
        _ => return Err(SelftestFixtureError("common output purpose differs")),
    })
}

/// A common fixture declaration violates its closed representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SelftestFixtureError(pub(super) &'static str);

impl fmt::Display for SelftestFixtureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for SelftestFixtureError {}

/// Decodes exactly the four common rows in governed UTF-8 fixture-id order.
///
/// The caller owns byte authentication, build provenance and route expansion. This function
/// does not accept a four-row array as a complete roster, execute a fixture or derive an answer.
pub fn decode_common_selftest_rows(
    value: &ProtocolJsonValue,
) -> Result<Vec<CommonSelftestFixture>, SelftestFixtureError> {
    let ProtocolJsonValue::Array(rows) = value else {
        return Err(SelftestFixtureError(
            "common selftest rows must be an array",
        ));
    };
    if rows.len() != DEFINITIONS.len() {
        return Err(SelftestFixtureError(
            "common selftest declaration requires four rows",
        ));
    }
    rows.iter()
        .zip(DEFINITIONS)
        .map(|(row, definition)| decode_row(row, definition))
        .collect()
}

fn decode_row(
    value: &ProtocolJsonValue,
    (fixture_id, contract_id): (&str, &str),
) -> Result<CommonSelftestFixture, SelftestFixtureError> {
    closed(
        value,
        &[
            "fixture_id",
            "purpose",
            "contract_id",
            "input_sha256",
            "comparison",
        ],
    )?;
    if text(field(value, "fixture_id")?)? != fixture_id
        || text(field(value, "purpose")?)? != fixture_id
        || text(field(value, "contract_id")?)? != contract_id
    {
        return Err(SelftestFixtureError(
            "common selftest definition or order mismatch",
        ));
    }
    let comparison = field(value, "comparison")?;
    closed(comparison, &["kind", "expected_sha256"])?;
    if text(field(comparison, "kind")?)? != "exact_bytes" {
        return Err(SelftestFixtureError(
            "common selftest comparison must be exact bytes",
        ));
    }
    Ok(CommonSelftestFixture {
        fixture_id: fixture_id.into(),
        contract_id: contract_id.into(),
        input_sha256: digest(field(value, "input_sha256")?)?.into(),
        expected_sha256: digest(field(comparison, "expected_sha256")?)?.into(),
    })
}

pub(super) fn closed(
    value: &ProtocolJsonValue,
    names: &[&str],
) -> Result<(), SelftestFixtureError> {
    let fields = value
        .object_members()
        .ok_or(SelftestFixtureError("fixture object required"))?;
    if fields.len() != names.len()
        || names.iter().any(|expected| {
            fields
                .iter()
                .filter(|(name, _)| name.as_ref() == *expected)
                .count()
                != 1
        })
    {
        return Err(SelftestFixtureError(
            "fixture object fields are not closed and unique",
        ));
    }
    Ok(())
}

pub(super) fn field<'value>(
    value: &'value ProtocolJsonValue,
    name: &str,
) -> Result<&'value ProtocolJsonValue, SelftestFixtureError> {
    value
        .object_members()
        .and_then(|fields| fields.iter().find(|(key, _)| key.as_ref() == name))
        .map(|(_, value)| value)
        .ok_or(SelftestFixtureError("fixture field absent"))
}

pub(super) fn text(value: &ProtocolJsonValue) -> Result<&str, SelftestFixtureError> {
    match value {
        ProtocolJsonValue::String(value) => Ok(value),
        _ => Err(SelftestFixtureError("fixture string required")),
    }
}

pub(super) fn digest(value: &ProtocolJsonValue) -> Result<&str, SelftestFixtureError> {
    let value = text(value)?;
    require_sha256(value).map_err(|_| SelftestFixtureError("fixture digest invalid"))?;
    Ok(value)
}

#[cfg(test)]
#[path = "when_common_selftest_rows_are_decoded_tests.rs"]
mod tests;
