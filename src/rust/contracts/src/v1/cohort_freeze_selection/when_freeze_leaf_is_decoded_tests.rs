//! Exact leaf grammar controls; model selection and exit classes belong to consumers.

use super::{FreezeLeafDecodeError as Error, decode_freeze_ordinals};

#[test]
fn should_decode_exact_empty_and_nonempty_freeze_leaves() {
    // Given: canonical empty and nonempty unsigned-string leaves.
    // When: backend-free decoding reads the exact leaf representations.
    // Then: values are retained without inventing an engine layout.
    assert_eq!(
        decode_freeze_ordinals(br#"{"frozen_cohort_ordinals":[]}"#),
        Ok(vec![])
    );
    assert_eq!(
        decode_freeze_ordinals(br#"{"frozen_cohort_ordinals":["0","12"]}"#),
        Ok(vec![0, 12])
    );
}

#[test]
fn should_separate_encoding_errors_from_closed_selection_errors() {
    // Given: malformed/noncanonical JSON versus well-formed unsupported leaf values.
    // When: each independently malformed encoding or selection is decoded.
    // Then: encoding and closed selection errors retain their distinct classes.
    for bytes in [b"{".as_slice(), b"{\"frozen_cohort_ordinals\": []}"] {
        assert_eq!(decode_freeze_ordinals(bytes), Err(Error::Encoding));
    }
    for bytes in [
        br#"{}"#.as_slice(),
        br#"{"frozen_cohort_ordinals":[0]}"#,
        br#"{"frozen_cohort_ordinals":["00"]}"#,
        br#"{"frozen_cohort_ordinals":["+1"]}"#,
        br#"{"frozen_cohort_ordinals":["18446744073709551616"]}"#,
        br#"{"frozen_cohort_ordinals":[],"unknown":null}"#,
    ] {
        assert_eq!(decode_freeze_ordinals(bytes), Err(Error::Selection));
    }
}
