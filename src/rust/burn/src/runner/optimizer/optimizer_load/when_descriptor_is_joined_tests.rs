//! Host-only descriptor admission order; dummy members do not claim a valid optimizer payload.

use super::{
    BurnOptimizerStateLoadArtifacts, BurnOptimizerStateLoadError as Error, authenticate_artifacts,
};
use kamerton_configuration::{
    AdmittedConfiguration, OptimizerStateArtifact, OptimizerStateCompatibility,
    OptimizerStatePayloadIdentity, OptimizerVariant, encode_optimizer_state_artifact,
};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::TensorPackResourceBudget;
use std::error::Error as StdError;

fn descriptor(configuration: &AdmittedConfiguration) -> Result<Vec<u8>, Box<dyn StdError>> {
    let artifact = OptimizerStateArtifact::new(
        configuration.configuration_sha256(),
        OptimizerStateCompatibility::derive(configuration)?,
        OptimizerVariant::AdamW32,
        &"a".repeat(64),
        OptimizerStatePayloadIdentity::from_bytes(b"state")?,
        OptimizerStatePayloadIdentity::from_bytes(b"ledger")?,
    )?;
    Ok(encode_optimizer_state_artifact(&artifact)?)
}

fn changed(
    configuration: &AdmittedConfiguration,
    field: &str,
) -> Result<AdmittedConfiguration, Box<dyn StdError>> {
    use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
    let mut value = parse_json(&configuration.serialize()?)?;
    let ProtocolJsonValue::Object(fields) = &mut value else {
        return Err("configuration absent".into());
    };
    let ProtocolJsonValue::Object(optimizer) = &mut fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "optimizer_configuration")
        .ok_or("optimizer absent")?
        .1
    else {
        return Err("optimizer not object".into());
    };
    optimizer
        .iter_mut()
        .find(|(name, _)| name.as_ref() == field)
        .ok_or("field absent")?
        .1 = ProtocolJsonValue::Number("0.5".into());
    let bytes = canonicalize_protocol_json(&value)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

#[test]
fn should_preserve_source_configuration_and_compare_compatibility_before_payloads()
-> Result<(), Box<dyn StdError>> {
    // Given: a source descriptor, a compatible target learning-rate change and an incompatible beta.
    let source = crate::backend_adapter::training_configuration(OptimizerVariant::AdamW32)?;
    let bytes = descriptor(&source)?;
    let digest = sha256_hex(&bytes);
    let compatible = changed(&source, "learning_rate")?;
    let incompatible = changed(&source, "beta_one")?;
    let artifacts = BurnOptimizerStateLoadArtifacts::new(
        &bytes,
        b"state",
        b"ledger",
        bytes.len() as u64,
        &digest,
    );
    let budget = TensorPackResourceBudget::new(1, 1, 1);
    // When: authenticate the descriptor under a compatible target configuration.
    let members =
        authenticate_artifacts(&compatible, "adamw32", &"a".repeat(64), budget, artifacts)?;
    // Then: retain the producer identity, and reject compatibility before corrupt payloads.
    assert_eq!(
        members.source_configuration_sha256,
        source.configuration_sha256()
    );
    assert_ne!(
        members.source_configuration_sha256,
        compatible.configuration_sha256()
    );
    let corrupt = BurnOptimizerStateLoadArtifacts::new(
        &bytes,
        b"other",
        b"ledger",
        bytes.len() as u64,
        &digest,
    );
    assert!(matches!(
        authenticate_artifacts(&incompatible, "adamw32", &"a".repeat(64), budget, corrupt),
        Err(Error::CompatibilityMismatch("beta_one"))
    ));
    assert!(matches!(
        authenticate_artifacts(&compatible, "adamw32", &"a".repeat(64), budget, corrupt),
        Err(Error::PayloadAuthenticationFailed)
    ));
    assert!(matches!(
        authenticate_artifacts(&compatible, "adamw32", &"b".repeat(64), budget, artifacts),
        Err(Error::DescriptorMismatch)
    ));
    Ok(())
}
