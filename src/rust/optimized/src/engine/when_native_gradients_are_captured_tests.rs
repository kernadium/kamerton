//! Exact gradient artifact transport; test authorities are explicit fixtures, not producer proofs.

use super::test_support::{Fixture, engine, reference};
use super::{ComputeProfile, EngineError, GradientAuthority, Target};
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32(ComputeProfile::Binary32)]
#[case::bf16(ComputeProfile::BFloat16)]
fn should_capture_actual_binary32_values_when_all_external_phase_identities_match(
    #[case] profile: ComputeProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: actual native gradients plus explicitly supplied non-golden transport authorities.
    let mut native = engine(Fixture::tiny(profile)?)?;
    native.forward(vec![0.1; 4], 2, "batch")?;
    let backward = native.backward(Target::MeanSquaredError(&[0.25; 4]), "batch")?;
    let observed = backward.gradients();
    let bytes = observed.dump()?;
    let payload = reference("gradient_snapshot", &bytes);
    let input = raw_reference("input", &observed.input);
    let target = raw_reference("target", &observed.target);

    // When: capture adopts only the exact binary32 artifact under each matching external identity.
    let captured = native.capture_gradients(
        &bytes,
        GradientAuthority {
            configuration_sha256: native.configuration.configuration_sha256(),
            generation: observed.generation(),
            fingerprint: native.parameters.registry.parameter_fingerprint_sha256(),
            payload: &payload,
            input: &input,
            target: &target,
            batch_identity: observed.batch_identity(),
        },
    )?;

    // Then: all gradient bits, canonical serialization, and raw pre-rounding identities survive.
    assert_eq!(captured.values, observed.values);
    assert_eq!(captured.dump()?, bytes);
    assert_eq!(captured.input.sha256, observed.input.sha256);
    assert_eq!(captured.target.sha256, observed.target.sha256);
    Ok(())
}

#[rstest]
#[case::generation("generation")]
#[case::configuration("configuration")]
#[case::fingerprint("fingerprint")]
#[case::payload("payload")]
fn should_refuse_without_changing_masters_when_an_external_gradient_identity_differs(
    #[case] mutation: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a complete actual native gradient artifact and unchanged current masters.
    let mut native = engine(Fixture::tiny(ComputeProfile::BFloat16)?)?;
    native.forward(vec![0.1; 4], 2, "batch")?;
    let backward = native.backward(Target::MeanSquaredError(&[0.25; 4]), "batch")?;
    let observed = backward.gradients();
    let bytes = observed.dump()?;
    let payload = reference(
        "gradient_snapshot",
        if mutation == "payload" {
            b"wrong"
        } else {
            &bytes
        },
    );
    let input = raw_reference("input", &observed.input);
    let target = raw_reference("target", &observed.target);
    let before = native.parameters.dump()?.into_parts();
    let foreign = kamerton_cryptography::sha256_hex(b"foreign identity");

    // When: one independently supplied authority differs from the actual current phase.
    let result = native.capture_gradients(
        &bytes,
        GradientAuthority {
            configuration_sha256: if mutation == "configuration" {
                &foreign
            } else {
                native.configuration.configuration_sha256()
            },
            generation: if mutation == "generation" {
                &foreign
            } else {
                observed.generation()
            },
            fingerprint: if mutation == "fingerprint" {
                &foreign
            } else {
                native.parameters.registry.parameter_fingerprint_sha256()
            },
            payload: &payload,
            input: &input,
            target: &target,
            batch_identity: observed.batch_identity(),
        },
    );

    // Then: no phase is admitted and native masters remain byte-identical.
    assert!(matches!(result, Err(EngineError::Authority)));
    assert_eq!(native.parameters.dump()?.into_parts(), before);
    Ok(())
}

fn raw_reference(
    role: &str,
    identity: &super::content_identity::ContentIdentity,
) -> kamerton_contracts::v1::ArtifactReference {
    kamerton_contracts::v1::ArtifactReference::new(
        role.into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        format!("{role}.tpk").into(),
        identity.byte_count.to_string().into(),
        identity.sha256.clone().into(),
    )
}
