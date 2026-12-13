//! Actual Burn observations retained separately from expected content and numerical judgments.

#[cfg(any(feature = "cpu", feature = "rocm"))]
use super::selftest_fixture::json;
use super::selftest_fixture::{FixtureInventory, array, field, text};
use kamerton_contracts::v1::{ArtifactContentObservation, ProtocolJsonValue};
use kamerton_cryptography::sha256_hex;

#[cfg(test)]
#[path = "selftest_execution/when_common_results_are_bound_tests.rs"]
mod when_common_results_are_bound_tests;

pub(super) struct CommonResult {
    declaration: ProtocolJsonValue,
    output: ArtifactContentObservation,
}

pub(super) fn common(inventory: &FixtureInventory) -> Result<Vec<CommonResult>, String> {
    let declarations = array(field(&inventory.document, "common_rows")?)?;
    super::selftest_common::execute(inventory)?
        .into_iter()
        .zip(declarations)
        .map(|(row, declaration)| {
            if sha256_hex(&row.expected) != row.declaration.expected_sha256() {
                return Err("Burn expected common bytes differ".into());
            }
            Ok(CommonResult {
                declaration: declaration.clone(),
                output: ArtifactContentObservation::new(
                    row.declaration
                        .output_identity(&row.expected)
                        .map_err(|error| error.to_string())?,
                    row.observed,
                ),
            })
        })
        .collect()
}

pub(super) fn require_common(rows: &[CommonResult]) -> Result<(), String> {
    if rows.len() != 4 || rows.iter().any(|row| row.output.bytes().is_empty()) {
        return Err("Burn common result closure differs".into());
    }
    for row in rows {
        if text(field(&row.declaration, "purpose")?)?.is_empty() {
            return Err("Burn common result declaration absent".into());
        }
    }
    Ok(())
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "selftest_execution/error.rs"]
mod error;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "selftest_execution/native.rs"]
mod native;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) use error::SelftestExecutionError;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) use native::{NativeSelftest, execute_native};
