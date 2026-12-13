#[test]
fn should_count_adjacent_negative_values_and_signed_zeros_in_bit_order() {
    // Given: adjacent negative subnormals and the two zero encodings.
    let negative = f32::from_bits(0x8000_0001);
    // When: compare neighbors on either side of negative zero.
    let distance = super::binary32_ulp_distance;
    // Then: distance is symmetric, and the zero sign occupies one encoding.
    assert_eq!(distance(negative, -0.0), 1);
    assert_eq!(distance(0.0, negative), 2);
    assert_eq!(distance(negative, 0.0), 2);
}
