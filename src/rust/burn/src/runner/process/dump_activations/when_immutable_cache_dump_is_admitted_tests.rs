//! Device-free immutable dump admission, with no live numerical source substitution.

use super::admit;
use crate::process::backward_from_cache::when_cached_backward_is_admitted_tests::request;
use std::error::Error;

#[rstest::rstest]
#[case::cache("activation_cache")]
#[case::cache_report("activation_cache_report")]
fn should_require_null_workload_and_exact_original_cache_report_roles(
    #[case] name: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the closed null-workload dump and each missing/extra source role.
    assert!(admit(&request(true, "", false)?).is_ok());
    // When: one original immutable source or output declaration is absent.
    let observed = admit(&request(true, name, false)?);
    // Then: dump neither computes a replacement nor discovers another producer.
    assert!(observed.is_err());
    assert!(admit(&request(true, "", true)?).is_err());
    assert!(admit(&request(false, "", false)?).is_err());
    Ok(())
}
