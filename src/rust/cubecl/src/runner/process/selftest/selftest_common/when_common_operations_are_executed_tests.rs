//! Actual common product execution and independently retained-answer controls.

use kamerton_contracts::v1::decode_common_selftest_rows;

use super::super::operation_failure::{OperationFailure, OperationFailureClass};
use super::{FixtureInventory, compare, execute, field};

#[test]
fn should_execute_four_ordinary_product_operations_against_retained_answers()
-> Result<(), OperationFailure> {
    // Given: the pinned shared inventory and every independently authenticated CAS member.
    let inventory = FixtureInventory::load()?;
    // When: actual scalar conversion, engine parameter materialization, strict normal
    // conversion and the product Philox permutation execute, not fixture-answer helpers.
    execute(&inventory)?;
    // Then: all four complete observed byte streams matched the retained expected bytes.
    Ok(())
}

#[test]
fn should_refuse_an_observed_mismatch_without_blessing_a_new_expected_digest()
-> Result<(), OperationFailure> {
    // Given: each once-generated common expectation authenticated before execution.
    let inventory = FixtureInventory::load()?;
    let rows = decode_common_selftest_rows(field(&inventory.document, "common_rows")?)
        .map_err(OperationFailure::io)?;
    for row in rows {
        let mut observed = inventory.bytes(row.expected_sha256())?.to_vec();
        observed[0] ^= 1;
        // When: a full observed stream differs by one bit from that immutable expectation.
        let Err(failure) = compare(&inventory, &row, &observed) else {
            return Err(OperationFailure::failed(
                "observed-mismatch control survived",
            ));
        };
        // Then: this is a numerical/exact mismatch, never missing-evidence success or a repin.
        assert_eq!(failure.class, OperationFailureClass::Failed);
    }
    Ok(())
}

#[test]
fn should_refuse_an_unretained_payload_instead_of_synthesizing_fixture_bytes()
-> Result<(), OperationFailure> {
    // Given: the authenticated build-owned fixture inventory and an unretained digest.
    let inventory = FixtureInventory::load()?;
    let missing = "0".repeat(64);
    // When: the existing reader is asked for bytes absent from that inventory.
    let Err(failure) = inventory.bytes(&missing) else {
        return Err(OperationFailure::failed("missing-payload control survived"));
    };
    // Then: missing evidence remains an I/O failure, with no synthesized answer.
    assert_eq!(failure.class, OperationFailureClass::Io);
    Ok(())
}
