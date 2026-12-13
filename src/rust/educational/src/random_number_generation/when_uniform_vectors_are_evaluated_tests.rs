//! Retained rust_educational bit-vector tests over the consumed shared primitive.

use super::uniform_fraction;

#[cfg(test)]
mod when_a_word_is_converted_to_a_uniform_fraction {
    use rstest::rstest;

    use super::uniform_fraction;

    #[rstest]
    #[case::zero(0x0000_0000, 0x0000_0000)]
    #[case::low_byte_truncation(0x0000_00FF, 0x0000_0000)]
    #[case::least_positive_step(0x0000_0100, 0x3380_0000)]
    #[case::half(0x8000_0000, 0x3F00_0000)]
    #[case::maximum(0xFFFF_FFFF, 0x3F7F_FFFF)]
    fn should_match_frozen_bits_when_word_is_converted(
        #[case] word: u32,
        #[case] expected_bits: u32,
    ) {
        // Given: a PRNG word and its frozen full24 binary32 encoding.

        // When: the word is converted through the full24 closed-open mapping.
        let observed = uniform_fraction(word);

        // Then: the result has the exact retained binary32 bits.
        assert_eq!(observed.to_bits(), expected_bits);
    }
}
