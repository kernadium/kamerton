//! Boundary fixtures enter the real evidence constructors, never a parallel parser.

use super::*;
use rstest::rstest;

fn runtime_candidate(
    values: CapabilityEvidenceValues,
) -> Result<CapabilityEvidenceReference, CapabilityContractError> {
    CapabilityEvidenceReference::runtime_query(values, "query", device_key(ROUTE)?)
}

#[rstest]
#[case::minimum("1", None)]
#[case::maximum("18446744073709551615", None)]
#[case::zero("0", Some("invalid_positive_u64"))]
#[case::overflow("18446744073709551616", Some("invalid_positive_u64"))]
#[case::negative("-1", Some("invalid_positive_u64"))]
#[case::explicit_plus("+1", Some("invalid_positive_u64"))]
#[case::leading_zero("01", Some("invalid_positive_u64"))]
#[case::leading_space(" 1", Some("invalid_positive_u64"))]
#[case::trailing_space("1 ", Some("invalid_positive_u64"))]
#[case::empty("", Some("invalid_positive_u64"))]
fn should_preserve_canonical_byte_counts_when_evidence_is_admitted(
    #[case] count: &str,
    #[case] expected_error: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: one otherwise valid reference with the declared byte-count boundary.
    let mut values = evidence_values();
    values.evidence_byte_count = count.into();
    // When: the production constructor parses the actual positive-u64 field.
    let observed = runtime_candidate(values);
    // Then: invalid syntax refuses and valid extremal values retain their exact spelling.
    assert_eq!(error_code(&observed), expected_error);
    if expected_error.is_none() {
        assert_eq!(observed?.evidence_byte_count(), count);
    }
    Ok(())
}

#[rstest]
#[case::lowercase(
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    None
)]
#[case::short("abc", Some("invalid_sha256"))]
#[case::uppercase(
    "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF",
    Some("invalid_sha256")
)]
#[case::nonhex(
    "0123456789abcdeg0123456789abcdef0123456789abcdef0123456789abcdef",
    Some("invalid_sha256")
)]
fn should_authenticate_both_digests_when_evidence_identity_is_declared(
    #[case] digest: &str,
    #[case] expected_error: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: the same spelling is independently injected into each authenticated digest field.
    for producer_digest in [false, true] {
        let mut values = evidence_values();
        if producer_digest {
            values.producer_identity_sha256 = digest.into();
        } else {
            values.evidence_sha256 = digest.into();
        }
        // When: real evidence admission validates artifact and producer identities.
        let observed = runtime_candidate(values);
        // Then: neither field accepts a noncanonical digest or rewrites a valid one.
        assert_eq!(
            error_code(&observed),
            expected_error,
            "producer={producer_digest}"
        );
        if expected_error.is_none() {
            let evidence = observed?;
            assert_eq!(
                if producer_digest {
                    evidence.producer_identity_sha256()
                } else {
                    evidence.evidence_sha256()
                },
                digest
            );
        }
    }
    Ok(())
}

#[rstest]
#[case::relative("outputs/capability.json", None)]
#[case::leaf("capability.json", None)]
#[case::absolute("/outputs/capability.json", Some("invalid_evidence_path"))]
#[case::drive("C:capability.json", Some("invalid_evidence_path"))]
#[case::backslash("outputs\\capability.json", Some("invalid_evidence_path"))]
#[case::nul("outputs/capability\0.json", Some("invalid_evidence_path"))]
#[case::parent("outputs/../capability.json", Some("invalid_evidence_path"))]
#[case::current("outputs/./capability.json", Some("invalid_evidence_path"))]
#[case::empty_segment("outputs//capability.json", Some("invalid_evidence_path"))]
#[case::trailing_separator("outputs/", Some("invalid_evidence_path"))]
#[case::empty("", Some("empty_identity"))]
fn should_refuse_path_escape_when_retained_evidence_is_addressed(
    #[case] path: &str,
    #[case] expected_error: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: an artifact locator supplied by a capability producer.
    let mut values = evidence_values();
    values.evidence_path = path.into();
    // When: the real evidence constructor validates the retained relative path.
    let observed = runtime_candidate(values);
    // Then: unsafe path spellings refuse without changing a lawful locator.
    assert_eq!(error_code(&observed), expected_error);
    if expected_error.is_none() {
        assert_eq!(observed?.evidence_path(), path);
    }
    Ok(())
}

#[rstest]
#[case::document("", None)]
#[case::empty_key("/", None)]
#[case::escaped_tokens("/device~1name/~0value", None)]
#[case::escaped_tilde_then_digit("/~01", None)]
#[case::missing_root("predicate_value", Some("invalid_json_pointer"))]
#[case::unfinished_escape("/device~", Some("invalid_json_pointer"))]
#[case::unknown_escape("/device~2name", Some("invalid_json_pointer"))]
fn should_preserve_pointer_tokens_when_the_evidence_fact_is_selected(
    #[case] pointer: &str,
    #[case] expected_error: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: document-root, empty-key and escaped-token references plus adjacent malformed tokens.
    let mut values = evidence_values();
    values.evidence_json_pointer = pointer.into();
    // When: production evidence admission checks RFC6901 syntax.
    let observed = runtime_candidate(values);
    // Then: valid token spelling is retained and invalid escapes cannot address a fact.
    assert_eq!(error_code(&observed), expected_error);
    if expected_error.is_none() {
        assert_eq!(observed?.evidence_json_pointer(), pointer);
    }
    Ok(())
}

#[rstest]
#[case::leap_century("2000-02-29T23:59:59Z", None)]
#[case::leap_year("2024-02-29T00:00:00Z", None)]
#[case::ordinary_century("1900-02-28T12:30:45Z", None)]
#[case::thirty_day_month("2026-04-30T12:30:45Z", None)]
#[case::thirty_one_day_month("2026-01-31T12:30:45Z", None)]
#[case::nonleap_century("1900-02-29T12:30:45Z", Some("invalid_rfc3339_utc"))]
#[case::nonleap_year("2025-02-29T12:30:45Z", Some("invalid_rfc3339_utc"))]
#[case::month_overflow("2026-13-01T12:30:45Z", Some("invalid_rfc3339_utc"))]
#[case::zero_month("2026-00-01T12:30:45Z", Some("invalid_rfc3339_utc"))]
#[case::zero_day("2026-01-00T12:30:45Z", Some("invalid_rfc3339_utc"))]
#[case::day_overflow("2026-04-31T12:30:45Z", Some("invalid_rfc3339_utc"))]
#[case::hour_overflow("2026-01-01T24:00:00Z", Some("invalid_rfc3339_utc"))]
#[case::minute_overflow("2026-01-01T12:60:00Z", Some("invalid_rfc3339_utc"))]
#[case::second_overflow("2026-01-01T12:00:61Z", Some("invalid_rfc3339_utc"))]
#[case::missing_seconds("2026-01-01T12:00Z", Some("invalid_rfc3339_utc"))]
#[case::nondigit("202X-01-01T12:00:00Z", Some("invalid_rfc3339_utc"))]
#[case::wrong_date_separator("2026/01-01T12:00:00Z", Some("invalid_rfc3339_utc"))]
#[case::non_utc_suffix("2026-01-01T12:00:00z", Some("invalid_rfc3339_utc"))]
fn should_validate_calendar_expiry_when_named_target_evidence_is_admitted(
    #[case] expiry: &str,
    #[case] expected_error: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: a measured-target reference, not execution evidence or a current-time comparison.
    let values = evidence_values();
    // When: the actual named-target constructor validates the exact UTC calendar spelling.
    let observed = CapabilityEvidenceReference::measured_for_named_target(
        values,
        "named-target",
        "measurement",
        "contract-tests",
        expiry,
        "debt-entry",
    );
    // Then: leap/calendar/time bounds are enforced without inventing expiry or capability facts.
    assert_eq!(error_code(&observed), expected_error);
    if expected_error.is_none() {
        assert_eq!(observed?.expiry(), Some(expiry));
    }
    Ok(())
}

#[rstest]
#[case::bfloat16("bf16", None)]
#[case::excluded_fp16("fp16", Some("invalid_dtype"))]
#[case::binary32("fp32", None)]
#[case::alias("bfloat16", Some("invalid_dtype"))]
#[case::uppercase("FP32", Some("invalid_dtype"))]
fn should_keep_the_training_dtype_denominator_when_capability_rows_are_admitted(
    #[case] dtype: &str,
    #[case] expected_error: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: a capability DTO, never a model or execution dtype admission.
    let supported = false;
    // When: the real dtype row constructor selects its closed training denominator.
    let observed = DtypeCapabilityRow::new(dtype, supported, supported, supported);
    // Then: only BF16/FP32 answers are required; generic FP16 converters remain separate.
    assert_eq!(error_code(&observed), expected_error);
    if expected_error.is_none() {
        assert_eq!(observed?.dtype(), dtype);
    }
    Ok(())
}
