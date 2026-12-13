//! Exact current descriptor maximum and authentication-first persisted metadata controls.

use super::*;
use crate::optimizer::load_test_support::{load_fixture, training_configuration};
use kamerton_configuration::MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT as MAXIMUM_DESCRIPTOR_BYTE_COUNT;
use std::error::Error;

fn maximal_artifact() -> Result<OptimizerStateArtifact, Box<dyn Error>> {
    let configuration = training_configuration(2, 3, OptimizerVariant::HybridBlockwiseAdamW8Bit)?;
    let projection = OptimizerStateCompatibility::derive(&configuration)?;
    let bytes = String::from_utf8(projection.serialize()?)?
        .replace("0.8999999761581421", "0.0000010000497923101648")
        .replace("0.9990000128746033", "0.0000010000497923101648")
        .replace(projection.model_sha256(), &"f".repeat(64));
    let compatibility = OptimizerStateCompatibility::parse(bytes.as_bytes())?;
    let identity = PayloadIdentity::new(u64::MAX, &"f".repeat(64))?;
    Ok(OptimizerStateArtifact::new(
        &"f".repeat(64),
        compatibility,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        &"f".repeat(64),
        identity.clone(),
        identity,
    )?)
}

#[test]
fn should_attain_exact_descriptor_maximum_when_closed_descriptor_is_encoded()
-> Result<(), Box<dyn Error>> {
    // Given: the approved longest projection, maximal u64 member extents and fixed-width identities.
    let artifact = maximal_artifact()?;
    // When: rust_cubecl's current outer codec emits and authenticates that exact valid descriptor.
    let bytes = encode_artifact(&artifact)?;
    let digest = sha256_hex(&bytes);
    let decoded = decode_descriptor((&bytes, bytes.len() as u64, &digest))?;
    // Then: the exact current encoding fits the independently protected resource cap.
    assert_eq!(artifact.compatibility().serialize()?.len(), 707);
    assert_eq!(
        artifact.compatibility().sha256()?,
        "4a92c111b88598da2c096137ad10c8c3ab8abf8583c33b1d57f69c759b35aa3a"
    );
    assert_eq!(MAXIMUM_DESCRIPTOR_BYTE_COUNT, 1404);
    assert_eq!(bytes.len(), 1404);
    assert!(bytes.len() as u64 <= MAXIMUM_DESCRIPTOR_BYTE_COUNT);
    assert_eq!(
        digest,
        "be18a6e3aa8343191a2059bc4a3b617d2bf01b25b4ae211e70372c48c926c28d"
    );
    assert_eq!(decoded, artifact);
    Ok(())
}

#[test]
fn should_authenticate_outer_bytes_before_interpreting_descriptor() -> Result<(), Box<dyn Error>> {
    // Given: malformed JSON under independently invalid containing identities.
    let bytes = b"not json";
    let digest = sha256_hex(bytes);
    let cases = [
        (
            0,
            digest.as_str(),
            OptimizerStateLoadError::DescriptorExtentOutOfBounds,
        ),
        (
            MAXIMUM_DESCRIPTOR_BYTE_COUNT + 1,
            digest.as_str(),
            OptimizerStateLoadError::DescriptorExtentOutOfBounds,
        ),
        (
            bytes.len() as u64,
            "ABC",
            OptimizerStateLoadError::InvalidDescriptorSha256,
        ),
        (
            1,
            digest.as_str(),
            OptimizerStateLoadError::DescriptorByteCountMismatch {
                declared: 1,
                actual: 8,
            },
        ),
        (
            bytes.len() as u64,
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
            OptimizerStateLoadError::DescriptorAuthenticationFailed,
        ),
    ];
    // When: the descriptor-only authentication boundary checks every containing defect.
    for (count, sha256, expected) in cases {
        let observed = decode_descriptor((bytes, count, sha256));
        // Then: the specific containing refusal occurs before malformed JSON is interpreted.
        assert_eq!(observed.err(), Some(expected));
    }
    Ok(())
}

#[test]
fn should_refuse_reidentified_internal_inconsistency_before_target_comparison()
-> Result<(), Box<dyn Error>> {
    // Given: one current descriptor with truthfully reidentified but malformed persisted fields.
    let configuration = training_configuration(2, 3, OptimizerVariant::AdamW32)?;
    let fixture = load_fixture(&configuration, &"a".repeat(64))?;
    let original = String::from_utf8(fixture.descriptor_bytes.clone())?;
    let projection = OptimizerStateCompatibility::derive(&configuration)?;
    let variants = [
        original.replace(&projection.sha256()?, &"f".repeat(64)),
        original.replace("\"optimizer_variant\":\"adamw32\",\"parameter_generation_id\"", "\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\",\"parameter_generation_id\""),
        original.replace("\"contract_id\":", "\"extra\":0,\"contract_id\":"),
        original.replace("\"configuration_sha256\":", "\"configuration_sha256\":\"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff\",\"configuration_sha256\":"),
        original.replace(&format!(",\"optimizer_state_compatibility\":{},\"optimizer_state_compatibility_sha256\":\"{}\"", std::str::from_utf8(&projection.serialize()?)?, projection.sha256()?), ""),
        format!("{original}\n"),
    ];
    // When: each exact complete descriptor has a truthful containing count and SHA.
    for bytes in variants {
        let digest = sha256_hex(bytes.as_bytes());
        let observed = authenticate_artifact(
            &configuration,
            OptimizerStateLoadArtifacts::new(
                bytes.as_bytes(),
                &[],
                &[],
                bytes.len() as u64,
                &digest,
            ),
        );
        // Then: persisted state is invalid, not a target compatibility refusal or admitted record.
        assert_eq!(
            observed.err(),
            Some(OptimizerStateLoadError::InvalidDescriptor)
        );
    }
    Ok(())
}

#[test]
fn should_refuse_reidentified_projection_when_closed_fields_or_materialized_betas_differ()
-> Result<(), Box<dyn Error>> {
    // Given: current state with each exact projection rule independently violated.
    let configuration = training_configuration(2, 3, OptimizerVariant::AdamW32)?;
    let fixture = load_fixture(&configuration, &"a".repeat(64))?;
    let original = String::from_utf8(fixture.descriptor_bytes.clone())?;
    let projection = OptimizerStateCompatibility::derive(&configuration)?;
    let source = String::from_utf8(projection.serialize()?)?;
    let mutations = [
        (
            "adamw_with_cohort_products_v1",
            "adamw_with_cohort_products_v2",
        ),
        (
            "fp32_moment_tensors_v1",
            "dynamic_blockwise_q8_moment_tensors_v1",
        ),
        (
            "optimizer_state_tensorpack_and_ledger_v1",
            "optimizer_state_tensorpack_and_ledger_v2",
        ),
        (
            "residual_swiglu_mlp_parameter_roles_v1",
            "residual_swiglu_mlp_parameter_roles_v2",
        ),
        (
            "residual_swiglu_mlp_update_cohorts_v1",
            "residual_swiglu_mlp_update_cohorts_v2",
        ),
        (
            "cohort_bias_correction_freeze_reset_v1",
            "cohort_bias_correction_freeze_reset_v2",
        ),
        ("\"master_dtype\":\"fp32\"", "\"master_dtype\":\"fp64\""),
        ("\"beta_one\":0.8999999761581421", "\"beta_one\":0.9"),
        ("\"beta_one\":0.8999999761581421", "\"beta_one\":-0"),
        ("\"beta_two\":0.9990000128746033", "\"beta_two\":1"),
        ("\"beta_two\":0.9990000128746033", "\"beta_two\":true"),
        ("\"master_dtype\":", "\"extra\":{},\"master_dtype\":"),
    ];
    // When: the projection and complete descriptor hashes are recomputed after each mutation.
    for (before, after) in mutations {
        let changed = source.replace(before, after);
        assert_ne!(changed, source);
        let bytes = original
            .replace(&source, &changed)
            .replace(&projection.sha256()?, &sha256_hex(changed.as_bytes()));
        let digest = sha256_hex(bytes.as_bytes());
        let observed = authenticate_artifact(
            &configuration,
            OptimizerStateLoadArtifacts::new(
                bytes.as_bytes(),
                &[],
                &[],
                bytes.len() as u64,
                &digest,
            ),
        );
        // Then: exact closed persisted grammar still refuses before target comparison.
        assert_eq!(
            observed.err(),
            Some(OptimizerStateLoadError::InvalidDescriptor),
            "{before}"
        );
    }
    Ok(())
}
