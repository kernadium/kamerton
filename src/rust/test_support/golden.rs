//! Test-only current-suite lookup through the existing shared retained-data reader.

use std::{error::Error, path::Path};

/// Loads, never computes, one expected answer by semantic case, precision and artifact role.
pub(crate) fn artifact(roster: &str, mode: &str, role: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    Ok(kamerton_runner_support::read_current_golden_artifact(
        &root, roster, mode, role,
    )?)
}
