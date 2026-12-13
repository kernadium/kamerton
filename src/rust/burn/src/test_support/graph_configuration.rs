//! Shared admitted graph fixtures, with no runtime construction.

use kamerton_configuration::{
    AdmittedConfiguration, LossIdentity, configuration_sha256, parse_configuration,
    validate_configuration,
};
use std::{error::Error, io};

pub(crate) fn configuration_with_loss(
    output_bias: bool,
    loss_identity: LossIdentity,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let configuration_bytes = super::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "1a",
        "bf16",
        "configuration",
    )?;
    let payload = String::from_utf8(configuration_bytes)?
        .replacen(
            "\"accumulation_dtype\":\"fp64\"",
            "\"accumulation_dtype\":\"fp32\"",
            1,
        )
        .replacen("\"batch_size\":4", "\"batch_size\":2", 1)
        .replacen("\"input_width\":64", "\"input_width\":2", 1)
        .replacen("\"intermediate_width\":170", "\"intermediate_width\":2", 1)
        .replacen("\"model_width\":64", "\"model_width\":2", 1)
        .replacen("\"output_width\":64", "\"output_width\":2", 1)
        .replacen(
            "\"rms_epsilon\":9.5367431640625e-7",
            "\"rms_epsilon\":3.5",
            1,
        )
        .replacen(
            "\"output_bias\":true",
            if output_bias {
                "\"output_bias\":true"
            } else {
                "\"output_bias\":false"
            },
            1,
        )
        .replacen(
            "\"loss_identity\":\"mean_squared_error\"",
            match loss_identity {
                LossIdentity::MeanSquaredError => "\"loss_identity\":\"mean_squared_error\"",
                LossIdentity::SoftmaxCrossEntropy => "\"loss_identity\":\"softmax_cross_entropy\"",
            },
            1,
        )
        .into_bytes();
    let digest = configuration_sha256(&payload);
    let byte_count = u64::try_from(payload.len())?;
    with_burn_execution(validate_configuration(parse_configuration(
        &payload, byte_count, &digest,
    )?)?)
}

pub(super) fn with_burn_execution(
    configuration: AdmittedConfiguration,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    with_execution(configuration, &crate::process::test_admitted_execution())
}

pub(crate) fn with_execution(
    configuration: AdmittedConfiguration,
    execution: &kamerton_contracts::v1::ExecutionConfiguration,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
    let ProtocolJsonValue::Object(mut members) = parse_json(&configuration.serialize()?)? else {
        return Err(io::Error::other("manual reference configuration is not an object").into());
    };
    for (name, value) in &mut members {
        if name.as_ref() == "execution_configuration" {
            *value = execution.to_protocol_json();
        }
    }
    let payload = canonicalize_protocol_json(&ProtocolJsonValue::Object(members))?;
    Ok(AdmittedConfiguration::admit(
        &payload,
        payload.len() as u64,
        &configuration_sha256(&payload),
    )?)
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) fn with_dimensions(
    configuration: AdmittedConfiguration,
    [batch, input, model, intermediate, output]: [u64; 5],
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let mut text = String::from_utf8(configuration.serialize()?)?;
    for (name, value) in [
        ("batch_size", batch),
        ("input_width", input),
        ("model_width", model),
        ("intermediate_width", intermediate),
        ("output_width", output),
    ] {
        text = text.replacen(&format!("\"{name}\":2"), &format!("\"{name}\":{value}"), 1);
    }
    let payload = text.into_bytes();
    Ok(AdmittedConfiguration::admit(
        &payload,
        payload.len() as u64,
        &configuration_sha256(&payload),
    )?)
}
