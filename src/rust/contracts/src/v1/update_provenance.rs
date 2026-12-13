//! Closed optimizer update/train evidence, independent of consumer selection and state adoption.

mod cyclic;
pub use cyclic::validate_cyclic_train_updates;

use super::{
    ArtifactContentIdentity as ContentIdentity, ArtifactReference, ProtocolJsonValue,
    SuccessfulProducerReport as ProducerReport,
    SuccessfulProducerReportDecodeError as ProducerReportError, require_producer_sha256_member,
};

/// Each side's closed members.
const SIDE_MEMBERS: [&str; 6] = [
    "optimizer_state",
    "optimizer_state_tensorpack",
    "parameter_generation_id",
    "parameters",
    "neuron_reset_ledger",
    "update_count",
];
/// Evidence member, producer input role (before) and producer output role (after).
const BINDINGS: [(&str, &str, &str); 4] = [
    ("optimizer_state", "optimizer_state", "next_optimizer_state"),
    (
        "optimizer_state_tensorpack",
        "optimizer_state_tensorpack",
        "next_optimizer_state_tensorpack",
    ),
    ("parameters", "parameters", "next_parameters"),
    (
        "neuron_reset_ledger",
        "neuron_reset_ledger",
        "next_neuron_reset_ledger",
    ),
];

/// Validates closed update evidence against the report's own artifacts; returns its `after` side.
///
/// This representation check does not select allowed producer verbs, authenticate external
/// artifacts, authorize reset events, or adopt a generation. The consumer must establish those
/// joins independently before trusting any returned field.
///
/// # Errors
/// Returns malformed representation or a well-formed internally contradictory report.
pub fn validate_update_provenance(
    report: &ProducerReport,
) -> Result<&ProtocolJsonValue, ProducerReportError> {
    let malformed = ProducerReportError::Malformed;
    if !matches!(
        report.provenance("source_state_configuration_sha256"),
        Some(ProtocolJsonValue::String(_))
    ) {
        return Err(malformed("update producer source configuration absent"));
    }
    let evidence = report
        .provenance("update_evidence")
        .filter(|evidence| {
            closed(
                evidence,
                &["after", "before", "freeze_selection_artifact_identity"],
            )
        })
        .ok_or(malformed("update evidence is not the closed object"))?;
    let side = |name: &str, after: bool| {
        let value = evidence
            .object_member(name)
            .filter(|value| closed(value, &SIDE_MEMBERS))
            .ok_or(malformed("update evidence side is not the closed object"))?;
        require_bindings(report, value, after)?;
        Ok::<_, ProducerReportError>(value)
    };
    let (before, after) = (side("before", false)?, side("after", true)?);
    let unbound = ProducerReportError::Unbound;
    if require_producer_sha256_member(before, "parameter_generation_id")?
        == require_producer_sha256_member(after, "parameter_generation_id")?
    {
        return Err(unbound("update evidence generation did not advance"));
    }
    let updates = train_updates(report, before, after)?;
    let freeze = evidence
        .object_member("freeze_selection_artifact_identity")
        .and_then(ContentIdentity::decode)
        .ok_or(malformed("update freeze identity is malformed"))?;
    if Some(freeze) != report.input("freeze_selection").map(ContentIdentity::of)
        || count(before)?.checked_add(updates) != Some(count(after)?)
    {
        return Err(unbound(
            "update evidence does not record the producer's updates of its freeze selection",
        ));
    }
    Ok(after)
}

/// Checks the ordered train lineage against the report's own batch inputs and evidence ends.
fn train_updates(
    report: &ProducerReport,
    before: &ProtocolJsonValue,
    after: &ProtocolJsonValue,
) -> Result<u64, ProducerReportError> {
    let malformed = ProducerReportError::Malformed;
    let Some(ProtocolJsonValue::Array(steps)) = report.provenance("train_steps") else {
        return Err(malformed("train_steps must be an array"));
    };
    if report.verb() != "train" {
        return if steps.is_empty() {
            Ok(1)
        } else {
            Err(malformed("only train carries train_steps"))
        };
    }
    if let Some(control) = report.input("train_sequence_control") {
        return validate_cyclic_train_updates(report.inputs(), steps, before, after, control);
    }
    if steps.is_empty() {
        return Err(malformed("train requires nonempty step evidence"));
    }
    let mut incoming = require_producer_sha256_member(before, "parameter_generation_id")?;
    for (index, step) in steps.iter().enumerate() {
        let ordinal = format!("{index:08}");
        let generations = validate_step_record(report.inputs(), step, &ordinal)?;
        if generations.incoming != incoming || generations.outgoing == incoming {
            return Err(ProducerReportError::Unbound(
                "train step evidence is not a contiguous advancing generation chain",
            ));
        }
        incoming = generations.outgoing;
    }
    if incoming != require_producer_sha256_member(after, "parameter_generation_id")? {
        return Err(ProducerReportError::Unbound(
            "train step evidence does not end at the published generation",
        ));
    }
    u64::try_from(steps.len()).map_err(|_| malformed("train step count is out of range"))
}

struct StepGenerations {
    incoming: Box<str>,
    outgoing: Box<str>,
}

fn validate_step_record(
    inputs: &[ArtifactReference],
    step: &ProtocolJsonValue,
    expected_ordinal: &str,
) -> Result<StepGenerations, ProducerReportError> {
    let malformed = ProducerReportError::Malformed;
    let unbound = ProducerReportError::Unbound;
    if !closed(
        step,
        &[
            "step_ordinal",
            "input_artifact_identity",
            "target_artifact_identity",
            "loss",
            "incoming_parameter_generation_id",
            "outgoing_parameter_generation_id",
        ],
    ) {
        return Err(malformed("train step evidence is not the closed object"));
    }
    let Some(ordinal) = step.string_member("step_ordinal") else {
        return Err(malformed("train step ordinal is not a string"));
    };
    if ordinal.len() != 8 || !ordinal.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(malformed("train step ordinal spelling is invalid"));
    }
    if ordinal != expected_ordinal {
        return Err(unbound(
            "train step evidence is not a contiguous advancing generation chain",
        ));
    }
    let incoming = require_producer_sha256_member(step, "incoming_parameter_generation_id")?;
    let outgoing = require_producer_sha256_member(step, "outgoing_parameter_generation_id")?;
    let Some(ProtocolJsonValue::Number(loss)) = step.object_member("loss") else {
        return Err(malformed("train step loss is not numeric"));
    };
    let loss = loss
        .parse::<f64>()
        .map_err(|_| malformed("train step loss is malformed"))?;
    // The strict protocol JSON parser already requires a finite binary64 number.
    if f64::from(loss as f32) != loss {
        return Err(unbound("train step loss is not exact binary32"));
    }
    for kind in ["input", "target"] {
        let supplied = step
            .object_member(&format!("{kind}_artifact_identity"))
            .and_then(ContentIdentity::decode)
            .ok_or(malformed("train step batch identity is malformed"))?;
        let role = format!("step_{expected_ordinal}_{kind}");
        let expected = inputs
            .iter()
            .find(|artifact| artifact.name() == role)
            .map(ContentIdentity::of);
        if Some(supplied) != expected {
            return Err(unbound(
                "train step evidence does not bind its batch inputs",
            ));
        }
    }
    Ok(StepGenerations { incoming, outgoing })
}

/// Joins each closed state identity to the producer's actual input or output.
fn require_bindings(
    report: &ProducerReport,
    side: &ProtocolJsonValue,
    after: bool,
) -> Result<(), ProducerReportError> {
    for (name, input, output) in BINDINGS {
        let declared = side
            .object_member(name)
            .and_then(ContentIdentity::decode)
            .ok_or(ProducerReportError::Malformed(
                "update state identity is malformed",
            ))?;
        let artifact = if after {
            report.output(output)
        } else {
            report.input(input)
        };
        if Some(declared) != artifact.map(ContentIdentity::of) {
            return Err(ProducerReportError::Unbound(
                "update evidence side does not bind the report's state",
            ));
        }
    }
    Ok(())
}

fn closed(value: &ProtocolJsonValue, names: &[&str]) -> bool {
    value.object_members().is_some_and(|members| {
        members.len() == names.len()
            && names
                .iter()
                .all(|name| members.iter().any(|(member, _)| member.as_ref() == *name))
    })
}

pub(super) fn count(side: &ProtocolJsonValue) -> Result<u64, ProducerReportError> {
    match side.string_member("update_count") {
        Some(text) if is_canonical_decimal(text) => text
            .parse()
            .map_err(|_| ProducerReportError::Malformed("update count is out of range")),
        _ => Err(ProducerReportError::Malformed(
            "update count is not a canonical decimal string",
        )),
    }
}

fn is_canonical_decimal(text: &str) -> bool {
    text == "0"
        || (!text.is_empty()
            && !text.starts_with('0')
            && text.bytes().all(|byte| byte.is_ascii_digit()))
}

#[cfg(test)]
mod when_update_provenance_is_validated_tests;
