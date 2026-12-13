//! Closed retained train-step chain joins for historical parameter-generation authority.

use super::operation_error::OperationFailure;
use super::report_value::{closed, digest, field, text};
use super::request_roles::train_sequence::CONTROL_ROLE;
use kamerton_contracts::v1::{
    ArtifactReference, ProtocolJsonValue, SuccessfulProducerReportDecodeError,
    validate_cyclic_train_updates,
};

/// Requires either the complete contiguous ordered chain or valid cyclic final-step provenance.
pub fn validate(
    steps: &[ProtocolJsonValue],
    update: &ProtocolJsonValue,
    inputs: &[ArtifactReference],
) -> Result<u64, OperationFailure> {
    if let Some(control) = inputs
        .iter()
        .find(|artifact| artifact.name() == CONTROL_ROLE)
    {
        return validate_cyclic_train_updates(
            inputs,
            steps,
            field(update, "before")?,
            field(update, "after")?,
            control,
        )
        .map_err(|error| match error {
            SuccessfulProducerReportDecodeError::Malformed(message) => {
                OperationFailure::io(message)
            }
            SuccessfulProducerReportDecodeError::Unbound(message) => {
                OperationFailure::usage(message)
            }
        });
    }
    if steps.is_empty() {
        return Err(OperationFailure::io("train producer step evidence absent"));
    }
    let mut generation = digest(field(field(update, "before")?, "parameter_generation_id")?)?;
    for (ordinal, step) in steps.iter().enumerate() {
        generation = validate_one_shot_step(step, ordinal, generation, inputs)?;
    }
    if generation != digest(field(field(update, "after")?, "parameter_generation_id")?)? {
        return Err(OperationFailure::usage(
            "train producer final generation differs",
        ));
    }
    u64::try_from(steps.len()).map_err(OperationFailure::io)
}

fn validate_one_shot_step<'a>(
    step: &'a ProtocolJsonValue,
    ordinal: usize,
    generation: &'a str,
    inputs: &[ArtifactReference],
) -> Result<&'a str, OperationFailure> {
    closed(
        step,
        &[
            "step_ordinal",
            "input_artifact_identity",
            "target_artifact_identity",
            "loss",
            "incoming_parameter_generation_id",
            "outgoing_parameter_generation_id",
        ],
    )?;
    // PROTOCOL train_step_provenance uses exactly eight decimal ordinal digits.
    require_ordinal(field(step, "step_ordinal")?, ordinal)?;
    if digest(field(step, "incoming_parameter_generation_id")?)? != generation {
        return Err(OperationFailure::usage("train producer step chain differs"));
    }
    let outgoing = digest(field(step, "outgoing_parameter_generation_id")?)?;
    if outgoing == generation {
        return Err(OperationFailure::usage(
            "train producer step generation did not advance",
        ));
    }
    for role in ["input", "target"] {
        let name = format!("step_{ordinal:08}_{role}");
        super::report_value::require_content(
            field(step, &format!("{role}_artifact_identity"))?,
            super::producer_report::find(inputs, &name)?,
            "train producer batch identity differs",
        )?;
    }
    let ProtocolJsonValue::Number(loss) = field(step, "loss")? else {
        return Err(OperationFailure::io("train producer loss is not numeric"));
    };
    let loss = loss.parse::<f64>().map_err(OperationFailure::io)?;
    if f64::from(loss as f32) != loss {
        return Err(OperationFailure::usage(
            "train producer loss is not exact binary32",
        ));
    }
    Ok(outgoing)
}

fn require_ordinal(value: &ProtocolJsonValue, ordinal: usize) -> Result<(), OperationFailure> {
    // PROTOCOL train_step_provenance: step_ordinal is exactly eight decimal digits.
    let spelling = text(value)?;
    if spelling.len() != 8 || !spelling.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(OperationFailure::io(
            "train producer ordinal spelling is invalid",
        ));
    }
    if spelling != format!("{ordinal:08}") {
        return Err(OperationFailure::usage("train producer step chain differs"));
    }
    Ok(())
}

#[cfg(test)]
mod when_producer_train_is_validated_tests;
