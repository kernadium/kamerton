//! Cyclic `train_sequence_control` producer-report provenance validation.

use super::super::{
    ArtifactReference, MAXIMUM_SESSION_WORK, ProtocolJsonValue,
    SuccessfulProducerReportDecodeError as ProducerReportError, decode_cyclic_train_input_pairs,
    require_producer_sha256_member, require_train_sequence_control_format,
};
use super::{count, validate_step_record};

/// Validates cyclic `train_sequence_control` producer provenance against its inputs and bounds.
///
/// # Errors
/// Returns `Malformed` for representation defects or `Unbound` for cyclic lineage contradictions.
pub fn validate_cyclic_train_updates(
    inputs: &[ArtifactReference],
    steps: &[ProtocolJsonValue],
    before: &ProtocolJsonValue,
    after: &ProtocolJsonValue,
    control: &ArtifactReference,
) -> Result<u64, ProducerReportError> {
    let unbound = ProducerReportError::Unbound;
    require_train_sequence_control_format(control).map_err(unbound)?;
    let pair_count = decode_cyclic_train_input_pairs(inputs)
        .map_err(unbound)?
        .len();
    let completed = count(after)?
        .checked_sub(count(before)?)
        .filter(|&delta| (1..=MAXIMUM_SESSION_WORK as u64).contains(&delta))
        .ok_or(unbound(
            "cyclic train producer update count is outside session bounds",
        ))?;
    let [step] = steps else {
        return Err(unbound(
            "cyclic train producer must carry exactly one final inline transition",
        ));
    };
    let expected_ordinal = format!("{:08}", (completed - 1) % (pair_count as u64));
    let generations = validate_step_record(inputs, step, &expected_ordinal)?;
    let before_generation = require_producer_sha256_member(before, "parameter_generation_id")?;
    let after_generation = require_producer_sha256_member(after, "parameter_generation_id")?;
    if generations.outgoing != after_generation {
        return Err(unbound(
            "train step evidence does not end at the published generation",
        ));
    }
    if generations.outgoing == generations.incoming
        || (completed == 1 && generations.incoming != before_generation)
        || (completed > 1 && generations.incoming == before_generation)
    {
        return Err(unbound(
            "cyclic train producer inline transition is not contiguous or source-bound",
        ));
    }
    Ok(completed)
}

#[cfg(test)]
mod when_cyclic_update_provenance_is_validated_tests;
