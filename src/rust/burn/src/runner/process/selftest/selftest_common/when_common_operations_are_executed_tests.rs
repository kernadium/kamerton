//! Actual consumed production primitives, independent retained answers and closure controls.

use super::*;

#[test]
fn should_execute_all_four_actual_product_operations_against_retained_answers()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: exact build-owned inventory, complete CAS and retained suite authentication.
    let inventory = FixtureInventory::load()?;
    // When: production dtype, strict normal, Philox and actual Burn materialization execute.
    let rows = execute(&inventory)?;
    // Then: each whole byte stream matches its independently retained expected identity.
    require_exact(&rows)?;
    assert_eq!(rows.len(), 4);
    assert_eq!(
        rows.iter()
            .map(|row| row.declaration.fixture_id())
            .collect::<Vec<_>>(),
        [
            "dtype_scalar_conversion_kat",
            "initialization_kat",
            "normal_random_numbers_kat",
            "random_permutation_kat"
        ]
    );
    Ok(())
}

#[test]
fn should_refuse_each_wrong_observed_stream_without_regenerating_an_answer()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: actual product observations and immutable independently authenticated answers.
    let inventory = FixtureInventory::load()?;
    let mut rows = execute(&inventory)?;
    require_exact(&rows)?;
    // When: one bit of each actual observation is independently changed then restored.
    for index in 0..rows.len() {
        let original_digest = rows[index].declaration.expected_sha256().to_owned();
        rows[index].observed[0] ^= 1;
        // Then: every changed row is a failure and the expected identity remains unchanged.
        assert!(require_exact(&rows).is_err());
        assert_eq!(rows[index].declaration.expected_sha256(), original_digest);
        rows[index].observed[0] ^= 1;
        require_exact(&rows)?;
    }
    Ok(())
}

#[test]
fn should_refuse_missing_or_incomplete_common_observations()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: four actual complete observed streams and the authenticated fixed CAS.
    let inventory = FixtureInventory::load()?;
    let mut rows = execute(&inventory)?;
    // When: an unretained identity, a missing row and a missing observed payload are requested.
    assert!(inventory.bytes(&"0".repeat(64)).is_err());
    assert!(require_exact(&rows[..3]).is_err());
    rows[0].observed.clear();
    // Then: no missing source, partial closure or empty observation can become a common PASS.
    assert!(require_exact(&rows).is_err());
    Ok(())
}
