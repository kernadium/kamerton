//! Exact optimizer-state metadata identities and closed persisted-record refusal boundaries.

use super::persistence_test_support::{adam_fixture, admitted_configuration, descriptor};
use super::state_artifact::{MAXIMUM_DESCRIPTOR_BYTE_COUNT, decode_descriptor, encode_descriptor};
use super::{OptimizerStateArtifact, OptimizerStateCodecError, PayloadIdentity};
use crate::configuration::{OptimizerConfiguration, OptimizerStateCompatibility, OptimizerVariant};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::error::Error;

fn maximum_compatibility() -> Result<OptimizerStateCompatibility, Box<dyn Error>> {
    let fixture = adam_fixture()?;
    let beta = f64::from(f32::from_bits(0x3586_3973));
    let optimizer = OptimizerConfiguration::new(
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        0.01,
        beta,
        beta,
        1.0e-8,
        0.1,
    )?;
    let basis =
        OptimizerStateCompatibility::derive(&admitted_configuration(&fixture.plan, optimizer)?)?;
    let bytes =
        String::from_utf8(basis.serialize()?)?.replace(basis.model_sha256(), &"f".repeat(64));
    Ok(OptimizerStateCompatibility::parse(bytes.as_bytes())?)
}

#[test]
fn should_attain_exact_approved_maximal_projection_and_descriptor() -> Result<(), Box<dyn Error>> {
    // Given: the approved maximal model digest, hybrid variant and independently materialized beta bits.
    let projection = maximum_compatibility()?;
    let digest = "f".repeat(64);
    let artifact = OptimizerStateArtifact::new(
        &digest,
        projection.clone(),
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        &digest,
        PayloadIdentity::new(u64::MAX, &digest)?,
        PayloadIdentity::new(u64::MAX, &digest)?,
    )?;
    // When: both exact current closed records are canonically encoded.
    let projection_bytes = projection.serialize()?;
    let bytes = encode_descriptor(&artifact)?;
    // Then: the exact maximum is admitted and the next byte fails at the extent boundary.
    assert_eq!(projection_bytes.len(), 707);
    assert_eq!(
        projection.sha256()?,
        "4a92c111b88598da2c096137ad10c8c3ab8abf8583c33b1d57f69c759b35aa3a"
    );
    assert_eq!(MAXIMUM_DESCRIPTOR_BYTE_COUNT, 1404);
    assert_eq!(bytes.len(), 1404);
    assert_eq!(bytes.len() as u64, MAXIMUM_DESCRIPTOR_BYTE_COUNT);
    assert_eq!(
        kamerton_configuration::MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT,
        MAXIMUM_DESCRIPTOR_BYTE_COUNT
    );
    assert_eq!(
        sha256_hex(&bytes),
        "be18a6e3aa8343191a2059bc4a3b617d2bf01b25b4ae211e70372c48c926c28d"
    );
    assert_eq!(
        decode_descriptor(&bytes, bytes.len() as u64, &sha256_hex(&bytes))?,
        artifact
    );
    let mut oversized = bytes;
    oversized.push(b' ');
    assert_eq!(oversized.len(), 1405);
    assert!(matches!(
        decode_descriptor(&oversized, oversized.len() as u64, &sha256_hex(&oversized)),
        Err(OptimizerStateCodecError::PayloadExtentOutOfBounds)
    ));
    Ok(())
}

#[rstest]
#[case::algorithm("adamw_with_cohort_products_v1", "adamw_with_cohort_products_v2")]
#[case::codec("fp32_moment_tensors_v1", "dynamic_blockwise_q8_moment_tensors_v1")]
#[case::encoding(
    "optimizer_state_tensorpack_and_ledger_v1",
    "optimizer_state_tensorpack_and_ledger_v2"
)]
#[case::role(
    "residual_swiglu_mlp_parameter_roles_v1",
    "residual_swiglu_mlp_parameter_roles_v2"
)]
#[case::cohort(
    "residual_swiglu_mlp_update_cohorts_v1",
    "residual_swiglu_mlp_update_cohorts_v2"
)]
#[case::bias(
    "cohort_bias_correction_freeze_reset_v1",
    "cohort_bias_correction_freeze_reset_v2"
)]
#[case::master("\"master_dtype\":\"fp32\"", "\"master_dtype\":\"fp64\"")]
#[case::beta_negative_zero("\"beta_one\":0.8999999761581421", "\"beta_one\":-0")]
#[case::beta_not_materialized("\"beta_one\":0.8999999761581421", "\"beta_one\":0.9")]
#[case::beta_outside("\"beta_two\":0.949999988079071", "\"beta_two\":1")]
#[case::beta_boolean("\"beta_two\":0.949999988079071", "\"beta_two\":true")]
#[case::unknown("\"master_dtype\":", "\"extra\":0,\"master_dtype\":")]
#[case::duplicate("\"master_dtype\":", "\"master_dtype\":\"fp32\",\"master_dtype\":")]
fn should_refuse_reidentified_malformed_projection_before_target_comparison(
    #[case] before: &str,
    #[case] after: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a persisted record with one unsupported field or numeric representation.
    let fixture = adam_fixture()?;
    let original = descriptor(&fixture.dump)?;
    let projection = original.optimizer_state_compatibility();
    let changed = String::from_utf8(projection.serialize()?)?.replace(before, after);
    assert_ne!(changed.as_bytes(), projection.serialize()?);
    let bytes = String::from_utf8(fixture.dump.descriptor_bytes().to_vec())?
        .replace(std::str::from_utf8(&projection.serialize()?)?, &changed)
        .replace(&projection.sha256()?, &sha256_hex(changed.as_bytes()));
    // When: both containing identities are recomputed truthfully.
    let observed = decode_descriptor(
        bytes.as_bytes(),
        bytes.len() as u64,
        &sha256_hex(bytes.as_bytes()),
    );
    // Then: persisted malformation is not disguised as target incompatibility.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::InvalidDescriptor)
    ));
    Ok(())
}

#[test]
fn should_reject_incomplete_six_field_descriptor_without_a_fallback() -> Result<(), Box<dyn Error>>
{
    // Given: a descriptor missing both required compatibility fields.
    let fixture = adam_fixture()?;
    let original = descriptor(&fixture.dump)?;
    let projection = original.optimizer_state_compatibility();
    let current = String::from_utf8(fixture.dump.descriptor_bytes().to_vec())?;
    let removed = format!(
        ",\"optimizer_state_compatibility\":{},\"optimizer_state_compatibility_sha256\":\"{}\"",
        std::str::from_utf8(&projection.serialize()?)?,
        projection.sha256()?
    );
    let incomplete = current.replace(&removed, "");
    assert_ne!(incomplete, current);
    // When: the incomplete bytes have a truthful containing count and hash.
    let observed = decode_descriptor(
        incomplete.as_bytes(),
        incomplete.len() as u64,
        &sha256_hex(incomplete.as_bytes()),
    );
    // Then: descriptor decoding admits only the complete eight-field contract.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::InvalidDescriptor)
    ));
    Ok(())
}

#[test]
fn should_refuse_inner_digest_or_outer_variant_inconsistency() -> Result<(), Box<dyn Error>> {
    // Given: canonical descriptors with either a false inner digest or a contradictory outer tag.
    let fixture = adam_fixture()?;
    let projection = descriptor(&fixture.dump)?
        .optimizer_state_compatibility()
        .clone();
    let original = String::from_utf8(fixture.dump.descriptor_bytes().to_vec())?;
    let variants = [
        original.replace(&projection.sha256()?, &"f".repeat(64)),
        original.replace(
            "\"optimizer_variant\":\"adamw32\",\"parameter_generation_id\"",
            "\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\",\"parameter_generation_id\"",
        ),
    ];
    // When: complete-file authentication succeeds independently for each corruption.
    for changed in variants {
        assert_ne!(changed, original);
        let result = decode_descriptor(
            changed.as_bytes(),
            changed.len() as u64,
            &sha256_hex(changed.as_bytes()),
        );
        // Then: no self-inconsistent descriptor is returned.
        assert!(matches!(
            result,
            Err(OptimizerStateCodecError::InvalidDescriptor)
        ));
    }
    Ok(())
}
