//! Shared unsigned-table words and scale-based logical-zero controls.

use super::*;
use rstest::rstest;
use std::error::Error;

fn table() -> [f32; 256] {
    decode_blockwise_q8_codebook_payload(&reconstruct_blockwise_q8_codebook_payload(
        BlockwiseQ8MomentKind::Second,
    ))
}

#[rstest]
#[case::unit(0x3f80_0000, 0x336c_3924, 0x34ae_7baa)]
#[case::smallest_normal(0x0080_0000, 0x0000_0000, 0x0000_0003)]
fn should_decode_positive_table_words_with_one_rounding_and_permitted_underflow(
    #[case] scale_bits: u32,
    #[case] first_bits: u32,
    #[case] second_bits: u32,
) -> Result<(), Box<dyn Error>> {
    // Given: the zero-free unsigned table and a valid endpoint-bearing code block.
    let codebook = table();
    assert!(
        codebook
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
    );
    let mut decoded = [f32::NAN; 3];
    // When: the shared representation leaf applies the prescribed binary32 multiplication.
    decode_blockwise_q8_moment_block(
        BlockwiseQ8MomentKind::Second,
        &codebook,
        &[0, 1, 255],
        f32::from_bits(scale_bits),
        &mut decoded,
    )?;
    // Then: scale-one code zero is positive, but the smallest normal scale can underflow it.
    assert_eq!(
        decoded.map(f32::to_bits),
        [first_bits, second_bits, scale_bits]
    );
    Ok(())
}

#[rstest]
#[case::zero(0)]
#[case::subnormal(1)]
#[case::below_table_minimum(0x336c_3923)]
#[case::equal_table_minimum(0x336c_3924)]
fn should_decide_zero_from_scale_not_the_minimum_table_word(
    #[case] scale_bits: u32,
) -> Result<(), Box<dyn Error>> {
    // Given: zero and small positive scales, including the new table minimum itself.
    let scale = f32::from_bits(scale_bits);
    let codes = if scale_bits == 0 { [0, 0] } else { [0, 255] };
    let mut decoded = [f32::NAN; 2];
    // When: persisted validation and decoding use the scale's actual zero identity.
    decode_blockwise_q8_moment_block(
        BlockwiseQ8MomentKind::Second,
        &table(),
        &codes,
        scale,
        &mut decoded,
    )?;
    // Then: positive scales preserve their endpoint, while the zero-scale block stays all zero.
    assert_eq!(decoded[1].to_bits(), scale_bits);
    if scale_bits == 0 {
        assert_eq!(decoded.map(f32::to_bits), [0, 0]);
    }
    Ok(())
}

#[rstest]
#[case::nan_scale(
    BlockwiseQ8MomentKind::First,
    &[0_u8],
    f32::NAN.to_bits(),
    BlockwiseQ8CodecError::NonFiniteValue,
    "blockwise-q8 value must be finite"
)]
#[case::infinite_scale(
    BlockwiseQ8MomentKind::Second,
    &[255_u8],
    f32::INFINITY.to_bits(),
    BlockwiseQ8CodecError::NonFiniteValue,
    "blockwise-q8 value must be finite"
)]
#[case::negative_zero_scale(
    BlockwiseQ8MomentKind::First,
    &[127_u8],
    0x8000_0000,
    BlockwiseQ8CodecError::InvalidValue,
    "blockwise-q8 value is outside its closed domain"
)]
#[case::negative_scale(
    BlockwiseQ8MomentKind::Second,
    &[255_u8],
    (-1.0_f32).to_bits(),
    BlockwiseQ8CodecError::InvalidValue,
    "blockwise-q8 value is outside its closed domain"
)]
#[case::zero_scale_nonzero_signed_code(
    BlockwiseQ8MomentKind::First,
    &[0_u8, 127_u8],
    0,
    BlockwiseQ8CodecError::InvalidValue,
    "blockwise-q8 value is outside its closed domain"
)]
#[case::zero_scale_nonzero_unsigned_code(
    BlockwiseQ8MomentKind::Second,
    &[0_u8, 1_u8],
    0,
    BlockwiseQ8CodecError::InvalidValue,
    "blockwise-q8 value is outside its closed domain"
)]
#[case::positive_signed_missing_endpoint(
    BlockwiseQ8MomentKind::First,
    &[1_u8, 127_u8, 254_u8],
    1.0_f32.to_bits(),
    BlockwiseQ8CodecError::InvalidValue,
    "blockwise-q8 value is outside its closed domain"
)]
#[case::positive_unsigned_missing_endpoint(
    BlockwiseQ8MomentKind::Second,
    &[0_u8, 254_u8],
    1.0_f32.to_bits(),
    BlockwiseQ8CodecError::InvalidValue,
    "blockwise-q8 value is outside its closed domain"
)]
#[case::empty_block(
    BlockwiseQ8MomentKind::First,
    &[],
    0,
    BlockwiseQ8CodecError::InvalidBlockExtent,
    "blockwise-q8 block extent is invalid"
)]
fn should_refuse_invalid_blockwise_q8_block_scales_extents_and_endpoints_when_validated(
    #[case] moment_kind: BlockwiseQ8MomentKind,
    #[case] codes: &[u8],
    #[case] scale_bits: u32,
    #[case] expected_error: BlockwiseQ8CodecError,
    #[case] expected_message: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a persisted block scale violating extent, finiteness, sign, zero-code, or endpoint rules.
    let scale = f32::from_bits(scale_bits);

    // When: the shared representation validator checks the block.
    let observed = validate_blockwise_q8_block(moment_kind, codes, scale);

    // Then: the observed refusal matches both the exact typed variant and its formatted message.
    let observed_error = observed
        .err()
        .ok_or("invalid blockwise-q8 block must refuse validation")?;
    assert_eq!(observed_error, expected_error);
    assert_eq!(observed_error.to_string(), expected_message);
    Ok(())
}

#[test]
fn should_authenticate_both_codebook_digests_and_refuse_oversized_or_mismatched_extents_when_decoded()
-> Result<(), Box<dyn Error>> {
    // Given: both moment roles, an oversized 257-code block, and a destination extent mismatch.
    let signed_payload = reconstruct_blockwise_q8_codebook_payload(BlockwiseQ8MomentKind::First);
    let unsigned_payload = reconstruct_blockwise_q8_codebook_payload(BlockwiseQ8MomentKind::Second);
    let oversized_codes = [127_u8; BLOCKWISE_Q8_BLOCK_SIZE + 1];
    let mut short_destination = [0.0_f32; 1];

    // When: digests are compared against protected identities and invalid extents are validated or decoded.
    let signed_digest = kamerton_cryptography::sha256_hex(&signed_payload);
    let unsigned_digest = kamerton_cryptography::sha256_hex(&unsigned_payload);
    let oversized_refusal =
        validate_blockwise_q8_block(BlockwiseQ8MomentKind::First, &oversized_codes, 0.0);
    let mismatch_refusal = decode_blockwise_q8_moment_block(
        BlockwiseQ8MomentKind::First,
        &decode_blockwise_q8_codebook_payload(&signed_payload),
        &[0, 127],
        1.0,
        &mut short_destination,
    );
    validate_blockwise_q8_block(BlockwiseQ8MomentKind::First, &[0, 127], 1.0)?;

    // Then: reconstructed codebooks and role constants match independent literal digests and invalid extents refuse.
    const EXPECTED_SIGNED_SHA256: &str =
        "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c";
    const EXPECTED_UNSIGNED_SHA256: &str =
        "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821";
    assert_eq!(signed_digest, EXPECTED_SIGNED_SHA256);
    assert_eq!(
        BlockwiseQ8MomentKind::First.codebook_payload_sha256(),
        EXPECTED_SIGNED_SHA256
    );
    assert_eq!(unsigned_digest, EXPECTED_UNSIGNED_SHA256);
    assert_eq!(
        BlockwiseQ8MomentKind::Second.codebook_payload_sha256(),
        EXPECTED_UNSIGNED_SHA256
    );
    assert_eq!(
        oversized_refusal,
        Err(BlockwiseQ8CodecError::InvalidBlockExtent)
    );
    assert_eq!(
        mismatch_refusal,
        Err(BlockwiseQ8CodecError::InvalidBlockExtent)
    );
    Ok(())
}
