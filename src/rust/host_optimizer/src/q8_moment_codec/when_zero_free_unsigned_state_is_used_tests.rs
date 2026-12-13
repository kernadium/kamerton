//! Zero-free unsigned nearest encoding and refusal of unsupported codec state before decoding.

use super::{decode_q8_moment_block, encode_q8_moment_block};
use crate::configuration::{OptimizerStateCompatibility, OptimizerVariant};
use crate::persistence_test_support::{
    RecordMutation, adam_fixture, admitted_configuration, descriptor, hybrid_fixture, load_exact,
    mutate_record, payloads_with_state,
};
use crate::{OptimizerMomentKind, OptimizerStateArtifactPayloads, OptimizerStateCodecError};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::unit(0x3f80_0000)]
#[case::below_table_minimum(0x336c_3923)]
#[case::equal_table_minimum(0x336c_3924)]
#[case::subnormal(1)]
fn should_encode_actual_zero_in_active_blocks_without_mistaking_small_scales_for_zero(
    #[case] scale_bits: u32,
) -> Result<(), Box<dyn Error>> {
    // Given: a logical zero beside a positive scale-setting value.
    let logical = [0.0, f32::from_bits(scale_bits)];
    let mut codes = [7; 2];
    let mut decoded = [f32::NAN; 2];
    // When: the existing shared host encoder uses plain nearest selection and then decodes.
    let scale = encode_q8_moment_block(OptimizerMomentKind::Second, &logical, &mut codes)?;
    decode_q8_moment_block(OptimizerMomentKind::Second, &codes, scale, &mut decoded)?;
    // Then: code zero is the nearest, not an encoder-floor special case or a zero-block signal.
    assert_eq!(scale.to_bits(), scale_bits);
    assert_eq!(codes, [0, 255]);
    assert_eq!(
        decoded[0].to_bits(),
        (scale * f32::from_bits(0x336c_3924)).to_bits()
    );
    assert_eq!(decoded[1].to_bits(), scale_bits);
    Ok(())
}

#[test]
fn should_keep_all_zero_unsigned_blocks_at_positive_zero_scale() -> Result<(), Box<dyn Error>> {
    // Given: an all-zero logical block and nonzero destination sentinels.
    let mut codes = [7; 2];
    let mut decoded = [f32::NAN; 2];
    // When: the ordinary unsigned producer and consumer process the block.
    let scale = encode_q8_moment_block(OptimizerMomentKind::Second, &[0.0; 2], &mut codes)?;
    decode_q8_moment_block(OptimizerMomentKind::Second, &codes, scale, &mut decoded)?;
    // Then: table positivity cannot turn an all-zero block into a positive-scale block.
    assert_eq!(scale.to_bits(), 0);
    assert_eq!(codes, [0; 2]);
    assert_eq!(decoded.map(f32::to_bits), [0; 2]);
    Ok(())
}

#[test]
fn should_bracket_the_first_unsigned_nearest_boundary_without_a_special_floor()
-> Result<(), Box<dyn Error>> {
    // Given: adjacent binary32 values bracketing the exact code0/code1 midpoint and a unit endpoint.
    // The exact midpoint is not representable in binary32; existing tie policy stays unchanged.
    let logical = [
        f32::from_bits(0x344c_02ce),
        f32::from_bits(0x344c_02cf),
        1.0,
    ];
    let mut codes = [7; 3];
    // When: ordinary binary64-distance nearest selection processes binary32 normalized values.
    let scale = encode_q8_moment_block(OptimizerMomentKind::Second, &logical, &mut codes)?;
    // Then: the adjacent values choose the adjacent codes, without a special minimum rule.
    assert_eq!(scale.to_bits(), 1.0_f32.to_bits());
    assert_eq!(codes, [0, 1, 255]);
    Ok(())
}

#[test]
fn should_refuse_unsupported_q8_codec_positive_scale_code_zero_state_before_moment_decode()
-> Result<(), Box<dyn Error>> {
    // Given: an authenticated state with a positive-scale unsigned block containing code zero.
    let fixture = hybrid_fixture()?;
    let scale_name = "input_projection.weight.second_moment.moment_scale";
    let code_name = "input_projection.weight.second_moment.moment_code";
    let scaled = mutate_record(
        fixture.dump.state_tensorpack_bytes(),
        scale_name,
        RecordMutation::FirstBinary32Bits(1.0_f32.to_bits()),
    )?;
    let state = mutate_record(&scaled, code_name, RecordMutation::FirstByte(255))?;
    let records = kamerton_tensorpack::decode_tensorpack(
        &state,
        &sha256_hex(&state),
        kamerton_tensorpack::TensorPackResourceBudget::new(u64::MAX, u32::MAX, u64::MAX),
    )?;
    let codes = records
        .iter()
        .find(|record| record.name().as_str() == code_name)
        .ok_or("codes")?;
    let scales = records
        .iter()
        .find(|record| record.name().as_str() == scale_name)
        .ok_or("scales")?;
    assert_eq!(&codes.payload()[..2], &[255, 0]);
    assert_eq!(&scales.payload()[..4], &1.0_f32.to_le_bytes());
    let current = payloads_with_state(&fixture.dump, &state)?;
    let _current_state = load_exact(&fixture.bindings()?, &current)?;
    let projection = descriptor(&current)?
        .optimizer_state_compatibility()
        .clone();
    let unsupported_projection = String::from_utf8(projection.serialize()?)?.replace(
        "dynamic_blockwise_q8_moment_tensors_v1",
        "unknown_q8_moment_tensors_v1",
    );
    let unsupported_descriptor = String::from_utf8(current.descriptor_bytes().to_vec())?
        .replace(
            std::str::from_utf8(&projection.serialize()?)?,
            &unsupported_projection,
        )
        .replace(
            &projection.sha256()?,
            &sha256_hex(unsupported_projection.as_bytes()),
        );
    let unsupported = OptimizerStateArtifactPayloads::capture(
        unsupported_descriptor.as_bytes(),
        &state,
        current.neuron_reset_generation_ledger_bytes(),
    )?;
    // When: the ordinary load boundary receives truthfully rehashed unsupported codec bytes.
    let observed = load_exact(&fixture.bindings()?, &unsupported);
    // Then: closed descriptor admission refuses the unsupported codec before moment decoding.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::InvalidDescriptor)
    ));
    Ok(())
}

#[test]
fn should_distinguish_q8_and_fp32_codec_identities_and_refuse_unsupported_codec_tag()
-> Result<(), Box<dyn Error>> {
    // Given: FP32 and hybrid configurations of the same current host fixture.
    let fixture = adam_fixture()?;
    let fp32 = OptimizerStateCompatibility::derive(&admitted_configuration(
        &fixture.plan,
        fixture.configuration,
    )?)?;
    let hybrid = crate::persistence_test_support::optimizer_configuration(
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    )?;
    let q8 = OptimizerStateCompatibility::derive(&admitted_configuration(&fixture.plan, hybrid)?)?;
    // When: current identities serialize and an unsupported q8 tag is offered to the closed parser.
    let fp32 = String::from_utf8(fp32.serialize()?)?;
    let q8 = String::from_utf8(q8.serialize()?)?;
    let unsupported = q8.replace(
        "dynamic_blockwise_q8_moment_tensors_v1",
        "unknown_q8_moment_tensors_v1",
    );
    // Then: FP32 and hybrid declare their distinct v1 codec identities and unsupported tags refuse.
    assert!(fp32.contains("\"optimizer_state_codec_id\":\"fp32_moment_tensors_v1\""));
    assert!(q8.contains("\"optimizer_state_codec_id\":\"dynamic_blockwise_q8_moment_tensors_v1\""));
    assert!(OptimizerStateCompatibility::parse(unsupported.as_bytes()).is_err());
    Ok(())
}
