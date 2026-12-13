//! Strict syntax and comparison primitives for authenticating SHA-256 hex identities.

/// Returns whether a value is exactly 64 lowercase ASCII hexadecimal digits.
#[must_use]
pub fn is_lowercase_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Compares two exact SHA-256 hexadecimal spellings without data-dependent byte exits.
///
/// Callers should validate untrusted expected identities with [`is_lowercase_sha256_hex`] first.
/// Differing lengths are rejected before the fixed-length byte comparison.
#[must_use]
pub fn sha256_hex_eq_constant_time(left: &str, right: &str) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut difference = 0_u8;
    for (left_byte, right_byte) in left.bytes().zip(right.bytes()) {
        difference |= left_byte ^ right_byte;
    }
    difference == 0
}

#[cfg(test)]
mod when_a_sha256_hex_identity_is_authenticated {
    use super::{is_lowercase_sha256_hex, sha256_hex_eq_constant_time};

    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn should_accept_only_exact_lowercase_sha256_hex_syntax_when_candidate_is_validated() {
        // Given: one published digest and adjacent noncanonical spellings.
        let uppercase = ABC.to_ascii_uppercase();
        let short = &ABC[..63];
        let mut nonhex = ABC.to_owned();
        nonhex.replace_range(..1, "g");

        // When: each candidate is checked by the shared authentication syntax owner.
        let observed = [
            is_lowercase_sha256_hex(ABC),
            is_lowercase_sha256_hex(&uppercase),
            is_lowercase_sha256_hex(short),
            is_lowercase_sha256_hex(&nonhex),
        ];

        // Then: only the exact 64-digit lowercase spelling is admitted.
        assert_eq!(observed, [true, false, false, false]);
    }

    #[test]
    fn should_compare_exact_sha256_hex_without_position_dependent_exits_when_candidate_is_checked()
    {
        // Given: an exact digest plus first-byte, last-byte, and length mismatches.
        let mut first = ABC.to_owned();
        first.replace_range(..1, "0");
        let mut last = ABC.to_owned();
        last.replace_range(63.., "0");

        // When: each candidate is compared through the shared fixed-length loop.
        let observed = [
            sha256_hex_eq_constant_time(ABC, ABC),
            sha256_hex_eq_constant_time(ABC, &first),
            sha256_hex_eq_constant_time(ABC, &last),
            sha256_hex_eq_constant_time(ABC, &ABC[..63]),
        ];

        // Then: only the byte-identical digest is accepted.
        assert_eq!(observed, [true, false, false, false]);
    }
}
