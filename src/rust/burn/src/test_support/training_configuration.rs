//! Shared optimizer graph fixture; no device construction or expected numerical derivation.

use kamerton_configuration::{
    AdmittedConfiguration, OptimizerVariant, configuration_sha256, parse_configuration,
    validate_configuration,
};
use std::error::Error;

#[cfg(feature = "cpu")]
pub(crate) fn training_configuration_with_loss(
    variant: OptimizerVariant,
    loss: kamerton_configuration::LossIdentity,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
    let base = training_configuration(variant)?;
    let mut document = parse_json(&base.serialize()?)?;
    let ProtocolJsonValue::Object(fields) = &mut document else {
        return Err("fixture configuration is not an object".into());
    };
    let (_, ProtocolJsonValue::Object(workload)) = fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "workload_configuration")
        .ok_or("fixture workload absent")?
    else {
        return Err("fixture workload is not an object".into());
    };
    let (_, identity) = workload
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "loss_identity")
        .ok_or("fixture loss absent")?;
    *identity = ProtocolJsonValue::String(
        match loss {
            kamerton_configuration::LossIdentity::MeanSquaredError => "mean_squared_error",
            kamerton_configuration::LossIdentity::SoftmaxCrossEntropy => "softmax_cross_entropy",
        }
        .into(),
    );
    let bytes = canonicalize_protocol_json(&document)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &configuration_sha256(&bytes),
    )?)
}

pub(crate) fn training_configuration(
    variant: OptimizerVariant,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let base = match variant {
        OptimizerVariant::AdamW32 => super::golden::read_current_golden_artifact(
            std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
            "2a",
            "fp32",
            "configuration",
        )?,
        OptimizerVariant::HybridBlockwiseAdamW8Bit => super::golden::read_current_golden_artifact(
            std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
            "3",
            "bf16",
            "configuration",
        )?,
    };
    let mut payload = String::from_utf8(base)?.replacen(
        "\"accumulation_dtype\":\"fp64\"",
        "\"accumulation_dtype\":\"fp32\"",
        1,
    );
    if variant == OptimizerVariant::AdamW32 {
        payload = payload
            .replacen(
                "\"compute_dtype\":\"fp32\"",
                "\"compute_dtype\":\"bf16\"",
                1,
            )
            .replacen(
                "\"storage_dtype\":\"fp32\"",
                "\"storage_dtype\":\"bf16\"",
                1,
            )
            .replacen("\"batch_size\":4", "\"batch_size\":2", 1)
            .replacen("\"block_count\":3", "\"block_count\":1", 1)
            .replacen("\"input_width\":64", "\"input_width\":2", 1)
            .replacen("\"intermediate_width\":170", "\"intermediate_width\":2", 1)
            .replacen("\"model_width\":64", "\"model_width\":2", 1)
            .replacen("\"output_width\":64", "\"output_width\":2", 1);
    } else {
        payload = payload
            .replacen("\"batch_size\":4", "\"batch_size\":1", 1)
            .replacen("\"block_count\":2", "\"block_count\":1", 1)
            .replacen("\"intermediate_width\":170", "\"intermediate_width\":64", 1)
            .replacen("\"output_width\":63", "\"output_width\":2", 1);
    }
    let payload = payload.into_bytes();
    let digest = configuration_sha256(&payload);
    super::graph_configuration::with_burn_execution(validate_configuration(parse_configuration(
        &payload,
        u64::try_from(payload.len())?,
        &digest,
    )?)?)
}
