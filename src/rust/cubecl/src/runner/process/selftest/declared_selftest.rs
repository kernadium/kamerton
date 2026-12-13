//! Engine-owned finite route declaration over the retained shared fixture inventory.
use kamerton_contracts::v1::expand_selftest_roster;
use kamerton_cryptography::sha256_hex;

pub(super) fn digest() -> Result<String, String> {
    Ok(sha256_hex(&roster()?))
}

pub(super) fn roster() -> Result<Vec<u8>, String> {
    let document = inventory()?;
    let executions = super::execution_resolution::admitted_executions();
    for execution in &executions {
        super::execution_resolution::resolve_execution(execution)
            .map_err(|error| error.to_string())?;
    }
    expand_selftest_roster(&document, &executions).map_err(|error| error.to_string())
}

pub(super) fn inventory() -> Result<kamerton_contracts::v1::ProtocolJsonValue, String> {
    kamerton_runner_support::read_selftest_inventory(
        kamerton_contracts::v1::SELFTEST_BUILD_INVENTORY,
        "rust_cubecl",
    )
}
