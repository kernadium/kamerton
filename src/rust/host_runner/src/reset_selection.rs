//! Authenticated canonical request-local coordinates, never an expected event or material claim.

use super::operation_error::OperationFailure;
use kamerton_configuration::ModelConfiguration;
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_host_optimizer::OptimizerResetCoordinate;

/// Admits exact canonical nonempty ordered model-bounded reset coordinates.
///
/// # Errors
/// Refuses byte representation, closed fields, ordering, or model extent mismatch.
pub fn admit(
    bytes: &[u8],
    model: &ModelConfiguration,
) -> Result<Vec<OptimizerResetCoordinate>, OperationFailure> {
    let value = kamerton_contracts::v1::parse_json(bytes).map_err(OperationFailure::io)?;
    if canonicalize_protocol_json(&value).map_err(OperationFailure::io)? != bytes {
        return Err(OperationFailure::io(
            "reset selection must have exact canonical JSON bytes",
        ));
    }
    let members = value
        .object_members()
        .ok_or_else(|| OperationFailure::usage("reset selection must be an object"))?;
    if members.len() != 1 || members[0].0.as_ref() != "selected_coordinates" {
        return Err(OperationFailure::usage("reset selection fields differ"));
    }
    let ProtocolJsonValue::Array(values) = &members[0].1 else {
        return Err(OperationFailure::usage(
            "reset coordinates must be an array",
        ));
    };
    let coordinates = values
        .iter()
        .map(|value| coordinate(value, model))
        .collect::<Result<Vec<_>, _>>()?;
    if coordinates.is_empty() || !coordinates.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(OperationFailure::usage(
            "reset coordinates must be nonempty, unique and ordered",
        ));
    }
    Ok(coordinates)
}

fn coordinate(
    value: &ProtocolJsonValue,
    model: &ModelConfiguration,
) -> Result<OptimizerResetCoordinate, OperationFailure> {
    let fields = value
        .object_members()
        .ok_or_else(|| OperationFailure::usage("reset coordinate must be an object"))?;
    if fields.len() != 2
        || fields[0].0.as_ref() != "block_number"
        || fields[1].0.as_ref() != "intermediate_index"
    {
        return Err(OperationFailure::usage("reset coordinate fields differ"));
    }
    let block = decimal(&fields[0].1)?;
    let intermediate = decimal(&fields[1].1)?;
    if block >= model.block_count() as u64 || intermediate >= model.intermediate_width() as u64 {
        return Err(OperationFailure::usage("reset coordinate is outside model"));
    }
    Ok(OptimizerResetCoordinate::new(block, intermediate))
}

fn decimal(value: &ProtocolJsonValue) -> Result<u64, OperationFailure> {
    let ProtocolJsonValue::String(text) = value else {
        return Err(OperationFailure::usage(
            "reset coordinate must be a decimal string",
        ));
    };
    let value = text.parse::<u64>().map_err(OperationFailure::usage)?;
    if value.to_string() != text.as_ref() {
        return Err(OperationFailure::usage("reset coordinate is not canonical"));
    }
    Ok(value)
}
