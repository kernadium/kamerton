//! Actual consumed production primitives, independent retained answers and closure controls.

use super::*;
use kamerton_host_runner::selftest::common_test_controls::{
    assert_common_observations_match_retained_answers, assert_incomplete_observations_refused,
    assert_mutated_observations_refused,
};

#[test]
fn should_execute_all_four_actual_product_operations_against_retained_answers()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: exact build-owned inventory, complete CAS and retained suite authentication.
    let inventory = FixtureInventory::load()?;
    // When: production dtype, strict normal, Philox and actual rust_educational materialization execute.
    let rows = execute(&inventory)?;
    // Then: each whole byte stream matches its independently retained expected identity.
    assert_common_observations_match_retained_answers(&rows, |observations| {
        require_exact(&inventory, observations)
    })?;
    Ok(())
}

#[test]
fn should_refuse_each_wrong_observed_stream_without_regenerating_an_answer()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: actual product observations and immutable independently authenticated answers.
    let inventory = FixtureInventory::load()?;
    let mut rows = execute(&inventory)?;
    // When: one bit of each actual observation is independently changed then restored.
    // Then: every changed row is refused with its fixture identity and expected digests stay unchanged.
    assert_mutated_observations_refused(&mut rows, |observations| {
        require_exact(&inventory, observations)
    })?;
    Ok(())
}

#[test]
fn should_refuse_missing_or_incomplete_common_observations()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: four actual complete observed streams and the authenticated fixed CAS.
    let inventory = FixtureInventory::load()?;
    let mut rows = execute(&inventory)?;
    // When: an unretained identity, a missing row and a missing observed payload are requested.
    // Then: no missing source, partial closure or empty observation can become a common PASS.
    assert_incomplete_observations_refused(
        inventory.bytes(&"0".repeat(64)),
        &mut rows,
        |observations| require_exact(&inventory, observations),
    );
    Ok(())
}
