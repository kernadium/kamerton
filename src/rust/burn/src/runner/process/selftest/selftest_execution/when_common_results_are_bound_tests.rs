//! Actual backend-free common result binding; no native execution is inferred.

use super::*;

#[test]
fn should_retain_four_actual_byte_identities_when_common_operations_execute()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: independent authenticated common sources and the build-owned Burn declaration.
    let inventory = FixtureInventory::load()?;
    // When: actual product operations return their own bytes through the shared binding owner.
    let rows = common(&inventory)?;
    require_common(&rows)?;
    // Then: all four exact checks match with selected output identities, not renamed fixtures.
    assert_eq!(rows.len(), 4);
    assert_eq!(
        rows.iter()
            .map(|row| row.output.observed().name.as_ref())
            .collect::<Vec<_>>(),
        [
            "scalar_conversion",
            "initial_parameters",
            "normal_random_numbers",
            "random_permutation"
        ]
    );
    assert!(rows.iter().all(|row| row.output.is_exact()));
    assert!(require_common(&rows[..3]).is_err());
    for row in rows {
        assert_eq!(
            row.output.observed().sha256.as_ref(),
            sha256_hex(row.output.bytes())
        );
    }
    Ok(())
}
