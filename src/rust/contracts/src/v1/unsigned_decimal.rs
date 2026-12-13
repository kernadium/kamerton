//! Canonical unsigned-decimal wire mechanism shared by closed descriptor and ledger grammars.

/// Appends the exact base-ten representation without leading zeroes or temporary allocation.
pub fn append_unsigned_decimal(bytes: &mut Vec<u8>, mut value: u64) {
    let mut digits = [0_u8; 20];
    let mut cursor = digits.len();
    loop {
        cursor -= 1;
        digits[cursor] = b'0' + (value % 10).to_le_bytes()[0];
        value /= 10;
        if value == 0 {
            break;
        }
    }
    bytes.extend_from_slice(&digits[cursor..]);
}

/// Reads one canonical unsigned prefix bounded by the caller's grammar-specific maximum.
///
/// Returns `None` for an absent/nondecimal prefix, leading zero, overflow or excess value.
/// Delimiters are not consumed; on late refusal the offset retains exactly the admitted prefix.
/// Positivity, quoting, delimiters and error classification remain the caller's responsibility.
pub fn read_unsigned_decimal(bytes: &[u8], offset: &mut usize, maximum: u64) -> Option<u64> {
    let first = bytes.get(*offset).copied().filter(u8::is_ascii_digit)?;
    if first == b'0' && bytes.get(*offset + 1).is_some_and(u8::is_ascii_digit) {
        return None;
    }
    let mut value = 0_u64;
    while let Some(byte) = bytes.get(*offset).copied() {
        if !byte.is_ascii_digit() {
            break;
        }
        value = value
            .checked_mul(10)
            .and_then(|current| current.checked_add(u64::from(byte - b'0')))
            .filter(|current| *current <= maximum)?;
        *offset += 1;
    }
    Some(value)
}

#[cfg(test)]
mod when_unsigned_decimal_is_encoded_tests {
    use super::*;

    #[rstest::rstest]
    #[case::zero(0, "0")]
    #[case::ordinary(123, "123")]
    #[case::maximum(u64::MAX, "18446744073709551615")]
    fn should_preserve_exact_digits_and_delimiter_when_unsigned_wire_value_is_round_tripped(
        #[case] value: u64,
        #[case] expected: &str,
    ) {
        // Given: independently fixed exact wire digits and a caller-owned output prefix.
        let mut bytes = b"prefix:".to_vec();
        // When: the common mechanism encodes then parses inside the caller's delimiters.
        append_unsigned_decimal(&mut bytes, value);
        bytes.push(b',');
        let mut offset = 7;
        let parsed = read_unsigned_decimal(&bytes, &mut offset, u64::MAX);
        // Then: exact digits, value and unconsumed delimiter match independent expectations.
        assert_eq!(&bytes[7..bytes.len() - 1], expected.as_bytes());
        assert_eq!(parsed, Some(value));
        assert_eq!(bytes[offset], b',');
    }

    #[rstest::rstest]
    #[case::absent("", u64::MAX, 0)]
    #[case::negative("-1", u64::MAX, 0)]
    #[case::leading_zero("01", u64::MAX, 0)]
    #[case::overflow("18446744073709551616", u64::MAX, 19)]
    #[case::grammar_limit("123", 12, 2)]
    fn should_refuse_invalid_prefix_without_consuming_unadmitted_digits(
        #[case] bytes: &str,
        #[case] maximum: u64,
        #[case] expected_offset: usize,
    ) {
        // Given: independently specified malformed or over-budget wire bytes.
        let mut offset = 0;
        // When: the shared unsigned mechanism parses under the caller's exact maximum.
        let parsed = read_unsigned_decimal(bytes.as_bytes(), &mut offset, maximum);
        // Then: refusal retains the exact admitted prefix offset and caller-owned bytes.
        assert_eq!(parsed, None);
        assert_eq!(offset, expected_offset);
    }
}
