//! CubeCL consumer proof for the shared Rust-family full24 conversion.

use super::uniform_fraction;

#[test]
fn should_match_all_frozen_bits_when_cubecl_consumes_full24_conversion() {
    // Given: every PRNG-001 full24 known-answer row.
    let cases = [
        (0x0000_0000, 0x0000_0000),
        (0x0000_00FF, 0x0000_0000),
        (0x0000_0100, 0x3380_0000),
        (0x8000_0000, 0x3F00_0000),
        (0xFFFF_FFFF, 0x3F7F_FFFF),
    ];

    // When: rust_cubecl invokes the exact shared full24 operation for each word.
    let observed = cases.map(|(word, _)| uniform_fraction(word).to_bits());

    // Then: low-byte discard, boundary steps, and the closed-open maximum all match exactly.
    for (index, (_, expected)) in cases.into_iter().enumerate() {
        assert_eq!(observed[index], expected);
    }
}
