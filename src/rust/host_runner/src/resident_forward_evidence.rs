//! Pure optional observation projection; engines own every executed capability witness.

use crate::operation_error::OperationFailure;
use kamerton_contracts::v1::{
    ProtocolJsonValue, TrainingStateResidencyInventory, canonicalize_protocol_json, parse_json,
};

/// Attaches one executed observation to canonical evidence without replacing an existing claim.
pub fn attach(
    evidence: &[u8],
    observed: &TrainingStateResidencyInventory,
) -> Result<Vec<u8>, OperationFailure> {
    let document = parse_json(evidence).map_err(OperationFailure::failed)?;
    let ProtocolJsonValue::Object(fields) = document else {
        return Err(OperationFailure::failed(
            "capability evidence object absent",
        ));
    };
    if fields
        .iter()
        .any(|(name, _)| name.as_ref() == "resident_forward_sequence")
    {
        return Err(OperationFailure::failed(
            "duplicate resident capability observation",
        ));
    }
    let mut fields = fields.into_vec();
    fields.push((
        "resident_forward_sequence".into(),
        observed.to_protocol_json(),
    ));
    Ok(canonicalize_protocol_json(&ProtocolJsonValue::Object(
        fields.into_boxed_slice(),
    ))?)
}

#[cfg(test)]
mod when_observations_are_attached_tests;
