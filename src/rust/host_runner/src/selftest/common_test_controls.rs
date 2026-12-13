//! Shared unit-test assertions for the four retained common selftest KATs.
//!
//! Each engine supplies its own observed rows and exact-match callback; no expected answer is
//! regenerated or relaxed here.

use super::common::CommonObservation;

const EXPECTED_COMMON_FIXTURE_IDS: [&str; 4] = [
    "dtype_scalar_conversion_kat",
    "initialization_kat",
    "normal_random_numbers_kat",
    "random_permutation_kat",
];

/// Verifies all four common primitive KAT rows match their retained expected identities in order.
///
/// # Errors
/// Returns the engine's exact-match refusal when any common observation differs.
pub fn assert_common_observations_match_retained_answers(
    rows: &[CommonObservation],
    require_exact: impl Fn(&[CommonObservation]) -> Result<(), String>,
) -> Result<(), String> {
    require_exact(rows)?;
    assert_eq!(rows.len(), EXPECTED_COMMON_FIXTURE_IDS.len());
    assert_eq!(
        rows.iter()
            .map(|row| row.declaration.fixture_id())
            .collect::<Vec<_>>(),
        EXPECTED_COMMON_FIXTURE_IDS
    );
    Ok(())
}

/// Verifies flipping one bit in each observed stream is refused without altering expected digests.
///
/// # Errors
/// Returns the engine's exact-match refusal when baseline or restored observations fail.
pub fn assert_mutated_observations_refused(
    rows: &mut [CommonObservation],
    require_exact: impl Fn(&[CommonObservation]) -> Result<(), String>,
) -> Result<(), String> {
    require_exact(rows)?;
    for index in 0..rows.len() {
        let fixture_id = rows[index].declaration.fixture_id().to_owned();
        let original_digest = rows[index].declaration.expected_sha256().to_owned();
        rows[index].observed[0] ^= 1;
        assert_eq!(
            require_exact(rows),
            Err(format!("common fixture {fixture_id} differs"))
        );
        assert_eq!(rows[index].declaration.expected_sha256(), original_digest);
        rows[index].observed[0] ^= 1;
        require_exact(rows)?;
    }
    Ok(())
}

/// Verifies unretained CAS digests, truncated observation closures, and empty payloads are refused.
pub fn assert_incomplete_observations_refused(
    unretained_lookup: Result<&[u8], String>,
    rows: &mut [CommonObservation],
    require_exact: impl Fn(&[CommonObservation]) -> Result<(), String>,
) {
    assert!(unretained_lookup.is_err());
    assert_eq!(
        require_exact(&rows[..3]),
        Err("common observation closure differs".into())
    );
    rows[0].observed.clear();
    assert_eq!(
        require_exact(rows),
        Err("common fixture dtype_scalar_conversion_kat differs".into())
    );
}
