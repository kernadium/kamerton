//! Retained rust_educational bit-vector tests over the consumed shared primitive.

use super::philox4x32_10;

#[cfg(test)]
mod when_philox4x32_receives_an_official_vector {
    use rstest::rstest;

    use super::philox4x32_10;

    #[rstest]
    #[case::zero_vector(
        [0, 0, 0, 0],
        [0, 0],
        [0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8]
    )]
    #[case::all_ones_vector(
        [u32::MAX, u32::MAX, u32::MAX, u32::MAX],
        [u32::MAX, u32::MAX],
        [0x408F_276D, 0x41C8_3B0E, 0xA20B_C7C6, 0x6D54_51FD]
    )]
    #[case::pi_derived_vector(
        [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344],
        [0xA409_3822, 0x299F_31D0],
        [0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1]
    )]
    fn should_match_published_words_when_official_vector_is_applied(
        #[case] counter: [u32; 4],
        #[case] key: [u32; 2],
        #[case] expected: [u32; 4],
    ) {
        // Given: an official Random123 counter, key, and expected four-word vector.

        // When: the independent Rust Philox4x32-10 permutation is applied.
        let observed = philox4x32_10(counter, key);

        // Then: every generated word matches the published vector exactly.
        assert_eq!(observed, expected);
    }
}
