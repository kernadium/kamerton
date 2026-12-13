//! Known answers for the shared bounded q8 decode/re-encode seam.

use std::error::Error;

use kamerton_cryptography::sha256_hex;
use rstest::rstest;

use super::q8_codebook::authenticated_codebook;
use super::q8_moment_codec::{decode_q8_moment_block, encode_q8_moment_block, nearest_code};
use super::{OptimizerMomentKind, OptimizerStateCodecError};

#[test]
fn should_match_signed_scale_one_codes_and_decoded_words() -> Result<(), Box<dyn Error>> {
    // Given: both signed zeros and frozen signed scale-one source values.
    let logical = [
        -1.0, -0.5, -0.1, -0.01, -0.0001, -0.0, 0.0, 0.0001, 0.01, 0.1, 0.5, 1.0,
    ];
    let mut codes = [0_u8; 12];
    let mut decoded = [0.0_f32; 12];

    // When: the shared block seam encodes and decodes the complete block.
    let scale = encode_q8_moment_block(OptimizerMomentKind::First, &logical, &mut codes)?;
    decode_q8_moment_block(OptimizerMomentKind::First, &codes, scale, &mut decoded)?;

    // Then: every code, canonical zero word, scale, and decoded word matches .NET.
    assert_eq!(
        codes,
        [0, 35, 64, 96, 120, 127, 127, 134, 158, 190, 219, 255]
    );
    assert_eq!(scale.to_bits(), 0x3f80_0000);
    assert_eq!(
        bits(&decoded),
        [
            0xbf7e_3333,
            0xbf00_3333,
            0xbdc9_eb85,
            0xbc1f_3b64,
            0xb8ba_1f4b,
            0,
            0,
            0x38ba_1f4b,
            0x3c1f_3b64,
            0x3dc9_eb85,
            0x3f00_3333,
            0x3f80_0000,
        ]
    );
    Ok(())
}

#[test]
fn should_match_unsigned_scale_one_codes_and_decoded_words() -> Result<(), Box<dyn Error>> {
    // Given: every frozen unsigned scale-one second-moment source value.
    let logical = [0.0, 1.0e-8, 1.0e-6, 1.0e-4, 0.01, 0.1, 0.5, 1.0];
    let mut codes = [0_u8; 8];
    let mut decoded = [0.0_f32; 8];

    // When: the unsigned block route performs canonical production and reconstruction.
    let scale = encode_q8_moment_block(OptimizerMomentKind::Second, &logical, &mut codes)?;
    decode_q8_moment_block(OptimizerMomentKind::Second, &codes, scale, &mut decoded)?;

    // Then: exact byte codes and binary32 results match the frozen route.
    assert_eq!(codes, [0, 0, 2, 14, 62, 126, 183, 255]);
    assert_eq!(
        bits(&decoded),
        [
            0x336c_3924,
            0x336c_3924,
            0x3550_0998,
            0x38c5_eb31,
            0x3c21_8937,
            0x3dcb_5c29,
            0x3efe_9999,
            0x3f80_0000
        ]
    );
    Ok(())
}

#[rstest]
#[case::signed(OptimizerMomentKind::First, 0x3f05_9999, 220)]
#[case::unsigned(OptimizerMomentKind::Second, 0x3df8_0000, 129)]
fn should_choose_lower_code_when_binary64_distances_tie(
    #[case] kind: OptimizerMomentKind,
    #[case] midpoint_bits: u32,
    #[case] expected_code: u8,
) -> Result<(), Box<dyn Error>> {
    // Given: an exact codebook midpoint beside a unit endpoint fixing scale to one.
    let logical = [f32::from_bits(midpoint_bits), 1.0];
    let mut codes = [0_u8; 2];

    // When: binary32 normalization and binary64 distance selection encode the block.
    let _scale = encode_q8_moment_block(kind, &logical, &mut codes)?;

    // Then: stable traversal order chooses the lower byte code at the exact tie.
    assert_eq!(codes[0], expected_code);
    Ok(())
}

#[rstest]
#[case::sole_zero(0x0000_0001, 0x8000_0001, 0x006c_e3ee, 127, 127)]
#[case::double_rounding(0x0000_0009, 0x8000_0009, 0x0000_004f, 191, 63)]
fn should_match_subnormal_division_producer_bytes(
    #[case] first_bits: u32,
    #[case] second_bits: u32,
    #[case] scale_bits: u32,
    #[case] first_code: u8,
    #[case] second_code: u8,
) -> Result<(), Box<dyn Error>> {
    // Given: two signed subnormals and the maximum-magnitude scale-setting endpoint.
    let logical = [
        f32::from_bits(first_bits),
        f32::from_bits(second_bits),
        f32::from_bits(scale_bits),
    ];
    let mut codes = [0_u8; 3];

    // When: exact binary32 division drives nearest-code selection.
    let scale = encode_q8_moment_block(OptimizerMomentKind::First, &logical, &mut codes)?;

    // Then: double-rounding-sensitive bytes and scale remain pinned.
    assert_eq!(codes, [first_code, second_code, 255]);
    assert_eq!(scale.to_bits(), scale_bits);
    Ok(())
}

#[rstest]
#[case::ordinary(1, 0x3dcc_cccd, 0xbdc8_7ae2)]
#[case::subnormal(120, 0x006c_e3ee, 0x8000_0279)]
fn should_match_binary32_rne_word_when_decoding_sensitive_product(
    #[case] code: u8,
    #[case] scale_bits: u32,
    #[case] expected_bits: u32,
) -> Result<(), Box<dyn Error>> {
    // Given: a sensitive signed code and an endpoint under one authenticated nonzero scale.
    let codes = [code, 255];
    let mut decoded = [0.0_f32; 2];

    // When: decode performs exactly one binary32-rounded multiplication per element.
    decode_q8_moment_block(
        OptimizerMomentKind::First,
        &codes,
        f32::from_bits(scale_bits),
        &mut decoded,
    )?;

    // Then: both the sensitive product and endpoint scale match canonical words.
    assert_eq!(bits(&decoded), [expected_bits, scale_bits]);
    Ok(())
}

#[test]
fn should_canonicalize_all_zero_blocks_and_refuse_invalid_inputs_atomically()
-> Result<(), Box<dyn Error>> {
    // Given: signed negative zeros plus destinations prefilled with caller-visible sentinels.
    let zeros = [-0.0_f32; 3];
    let mut zero_codes = [7_u8; 3];
    let mut refused_codes = [9_u8; 2];

    // When: zero encoding completes and a nonfinite block is separately refused.
    let scale = encode_q8_moment_block(OptimizerMomentKind::First, &zeros, &mut zero_codes)?;
    let refused = encode_q8_moment_block(
        OptimizerMomentKind::First,
        &[1.0, f32::NAN],
        &mut refused_codes,
    );

    // Then: positive-zero canonicalization succeeds and refusal leaves its destination untouched.
    assert_eq!(scale.to_bits(), 0);
    assert_eq!(zero_codes, [127; 3]);
    assert_eq!(refused_codes, [9; 2]);
    assert!(matches!(
        refused,
        Err(OptimizerStateCodecError::NonFiniteStateValue)
    ));
    Ok(())
}

#[rstest]
#[case::signed(
    OptimizerMomentKind::First,
    "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c",
    127
)]
#[case::unsigned(
    OptimizerMomentKind::Second,
    "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821",
    0
)]
fn should_match_retained_bytes_and_role_zero_rule_when_codebook_is_authenticated(
    #[case] kind: OptimizerMomentKind,
    #[case] expected_sha256: &str,
    #[case] zero_code: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: the exact retained little-endian binary32 payload identity for each table.
    let table = authenticated_codebook(kind)?;

    // When: every authenticated word is serialized in code order.
    let payload: Vec<u8> = table.iter().flat_map(|value| value.to_le_bytes()).collect();
    let zero_codes: Vec<usize> = table
        .iter()
        .enumerate()
        .filter_map(|(index, value)| (*value == 0.0).then_some(index))
        .collect();

    // Then: the signed map has its sole zero; unsigned entries are positive before scaling.
    assert_eq!(payload.len(), 1024);
    assert_eq!(sha256_hex(&payload), expected_sha256);
    if kind == OptimizerMomentKind::First {
        assert_eq!(zero_codes, [zero_code]);
        assert_eq!(table[zero_code].to_bits(), 0);
    } else {
        assert!(zero_codes.is_empty());
        assert!(table.iter().all(|value| *value > 0.0));
        assert_eq!(table[zero_code].to_bits(), 0x336c_3924);
    }
    Ok(())
}

#[test]
fn should_preserve_original_absmax_when_signed_negative_endpoint_is_lossy()
-> Result<(), Box<dyn Error>> {
    // Given: a negative maximum with no positive unit value in the logical source.
    let logical = [-1.0, 0.5];
    let mut codes = [0_u8; 2];
    let mut decoded = [0.0_f32; 2];

    // When: the original absmax drives normalization and the admitted codes are decoded.
    let scale = encode_q8_moment_block(OptimizerMomentKind::First, &logical, &mut codes)?;
    decode_q8_moment_block(OptimizerMomentKind::First, &codes, scale, &mut decoded)?;

    // Then: code zero is a valid endpoint without forcing its reconstructed magnitude to one.
    assert_eq!(scale.to_bits(), 0x3f80_0000);
    assert_eq!(codes, [0, 219]);
    assert_eq!(bits(&decoded), [0xbf7e_3333, 0x3f00_3333]);
    Ok(())
}

fn bits<const COUNT: usize>(values: &[f32; COUNT]) -> [u32; COUNT] {
    let mut output = [0_u32; COUNT];
    for (destination, value) in output.iter_mut().zip(values) {
        *destination = value.to_bits();
    }
    output
}

#[rstest]
#[case::signed(OptimizerMomentKind::First)]
#[case::unsigned(OptimizerMomentKind::Second)]
fn should_be_strictly_ascending_with_no_equal_values_when_codebook_is_authenticated(
    #[case] kind: OptimizerMomentKind,
) -> Result<(), Box<dyn Error>> {
    // Given: The authenticated codebook table for the moment role.
    let table = authenticated_codebook(kind)?;

    // When: Checking every adjacent pair across all 256 codebook entries.
    let mut strictly_ascending = true;
    let mut zero_equal_pairs = true;
    for window in table.windows(2) {
        let left = window[0];
        let right = window[1];
        if left.partial_cmp(&right) != Some(std::cmp::Ordering::Less) {
            strictly_ascending = false;
        }
        // In IEEE-754, -0.0 == +0.0 is true, so verify explicit equality and bit patterns.
        if left == right || left.to_bits() == right.to_bits() {
            zero_equal_pairs = false;
        }
    }

    // Then: Every codebook is strictly ascending with zero equal values.
    assert!(strictly_ascending);
    assert!(zero_equal_pairs);
    assert_eq!(table.len(), 256);
    Ok(())
}

#[rstest]
#[case::signed(OptimizerMomentKind::First)]
#[case::unsigned(OptimizerMomentKind::Second)]
fn should_match_linear_scan_oracle_when_searching_nearest_code(
    #[case] kind: OptimizerMomentKind,
) -> Result<(), Box<dyn Error>> {
    // Given: The authenticated codebook table for the moment role.
    let table = authenticated_codebook(kind)?;

    // When: Comparing nearest_code against the linear scan oracle across values, midpoints, ULPs, and samples.
    let codebook_mismatches = verify_oracle_matches_codebook(table);
    let ulp_mismatches = verify_oracle_matches_ulps(table);
    let sample_mismatches = verify_oracle_matches_samples(table);

    // Then: Binary search matches the linear scan oracle with zero mismatches.
    assert_eq!(codebook_mismatches, 0);
    assert_eq!(ulp_mismatches, 0);
    assert_eq!(sample_mismatches, 0);
    Ok(())
}

fn verify_oracle_matches_codebook(table: &[f32; 256]) -> usize {
    let mut mismatches = 0;
    for &value in table.iter() {
        if old_linear_nearest_code(value, table) != nearest_code(value, table) {
            mismatches += 1;
        }
    }
    for window in table.windows(2) {
        let mid = ((f64::from(window[0]) + f64::from(window[1])) / 2.0) as f32;
        if old_linear_nearest_code(mid, table) != nearest_code(mid, table) {
            mismatches += 1;
        }
    }
    mismatches
}

fn verify_oracle_matches_ulps(table: &[f32; 256]) -> usize {
    let mut mismatches = 0;
    for &value in table.iter() {
        mismatches += verify_center_ulps(value, table);
    }
    for window in table.windows(2) {
        let mid = ((f64::from(window[0]) + f64::from(window[1])) / 2.0) as f32;
        mismatches += verify_center_ulps(mid, table);
    }
    mismatches
}

fn verify_center_ulps(center: f32, table: &[f32; 256]) -> usize {
    let bits = center.to_bits();
    let mut mismatches = 0;
    for delta in -8..=8 {
        if delta == 0 {
            continue;
        }
        let neighbor = f32::from_bits((bits as i64 + delta) as u32);
        if !neighbor.is_nan()
            && (-2.0..=2.0).contains(&neighbor)
            && old_linear_nearest_code(neighbor, table) != nearest_code(neighbor, table)
        {
            mismatches += 1;
        }
    }
    mismatches
}

fn verify_oracle_matches_samples(table: &[f32; 256]) -> usize {
    let mut mismatches = 0;
    for i in 1..=1000_u32 {
        let pos = f32::from_bits(i);
        let neg = f32::from_bits(0x8000_0000 | i);
        if old_linear_nearest_code(pos, table) != nearest_code(pos, table) {
            mismatches += 1;
        }
        if old_linear_nearest_code(neg, table) != nearest_code(neg, table) {
            mismatches += 1;
        }
    }
    if old_linear_nearest_code(0.0, table) != nearest_code(0.0, table) {
        mismatches += 1;
    }
    if old_linear_nearest_code(-0.0, table) != nearest_code(-0.0, table) {
        mismatches += 1;
    }
    if old_linear_nearest_code(f32::NAN, table) != nearest_code(f32::NAN, table) {
        mismatches += 1;
    }
    for i in 0..100_000_u32 {
        let sample = -2.0_f32 + (i as f32) * (4.0 / 100_000.0);
        if old_linear_nearest_code(sample, table) != nearest_code(sample, table) {
            mismatches += 1;
        }
    }
    mismatches
}

fn old_linear_nearest_code(value: f32, codebook: &[f32; 256]) -> u8 {
    let value = f64::from(value);
    let mut nearest = 0_u8;
    let mut nearest_distance = signed_magnitude(f64::from(codebook[0]) - value);
    for (code, candidate) in (1_u8..=u8::MAX).zip(codebook.iter().copied().skip(1)) {
        let distance = signed_magnitude(f64::from(candidate) - value);
        if distance < nearest_distance {
            nearest = code;
            nearest_distance = distance;
        }
    }
    nearest
}

fn signed_magnitude(val: f64) -> f64 {
    if val < 0.0 { -val } else { val }
}
