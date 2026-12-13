//! Canonical request-local coordinate representation, without model or reset authority.

use super::OptimizerResetCoordinate;
use crate::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};

/// Encoding versus selected-value failure, mapped to the consumer's existing refusal policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResetSelectionDecodeError {
    /// The bytes are not canonical protocol JSON.
    Encoding,
    /// The closed nonempty sorted coordinate selection is invalid.
    Selection,
}

/// Decodes canonical nonempty sorted coordinates. The caller separately enforces model bounds.
///
/// # Errors
/// Refuses invalid JSON/canonical encoding or invalid closed coordinate representation.
pub fn decode_reset_coordinates(
    bytes: &[u8],
) -> Result<Vec<OptimizerResetCoordinate>, ResetSelectionDecodeError> {
    use ResetSelectionDecodeError::{Encoding, Selection};
    let value = parse_json(bytes).map_err(|_| Encoding)?;
    if canonicalize_protocol_json(&value).map_err(|_| Encoding)? != bytes {
        return Err(Encoding);
    }
    let Some([(name, ProtocolJsonValue::Array(items))]) = value.object_members() else {
        return Err(Selection);
    };
    if name.as_ref() != "selected_coordinates" || items.is_empty() {
        return Err(Selection);
    }
    let coordinates = items
        .iter()
        .map(coordinate)
        .collect::<Result<Vec<_>, _>>()?;
    if !coordinates.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(Selection);
    }
    Ok(coordinates)
}

fn coordinate(
    value: &ProtocolJsonValue,
) -> Result<OptimizerResetCoordinate, ResetSelectionDecodeError> {
    let Some([(block_name, block), (index_name, index)]) = value.object_members() else {
        return Err(ResetSelectionDecodeError::Selection);
    };
    if block_name.as_ref() != "block_number" || index_name.as_ref() != "intermediate_index" {
        return Err(ResetSelectionDecodeError::Selection);
    }
    Ok(OptimizerResetCoordinate::new(
        decimal(block)?,
        decimal(index)?,
    ))
}

fn decimal(value: &ProtocolJsonValue) -> Result<u64, ResetSelectionDecodeError> {
    let ProtocolJsonValue::String(text) = value else {
        return Err(ResetSelectionDecodeError::Selection);
    };
    let parsed = text
        .parse::<u64>()
        .map_err(|_| ResetSelectionDecodeError::Selection)?;
    if parsed.to_string() != text.as_ref() {
        return Err(ResetSelectionDecodeError::Selection);
    }
    Ok(parsed)
}

#[cfg(test)]
mod when_reset_selection_leaf_is_decoded_tests {
    use super::*;

    #[test]
    fn should_decode_values_without_selecting_model_bounds_or_reset_generations() {
        // Given: valid coordinates include values no particular engine model may admit.
        let bytes = br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"1"},{"block_number":"18446744073709551615","intermediate_index":"2"}]}"#;
        // When: the backend-free selection decoder reads only the coordinate representation.
        // Then: only representation is selected; caller-owned bounds and generation remain absent.
        assert_eq!(
            decode_reset_coordinates(bytes),
            Ok(vec![
                OptimizerResetCoordinate::new(0, 1),
                OptimizerResetCoordinate::new(u64::MAX, 2)
            ])
        );
    }

    #[test]
    fn should_refuse_encoding_separately_from_closed_selection_values() {
        // Given: malformed/noncanonical encodings and well-formed unsupported selections.
        // When: each exact byte sequence reaches the closed decoder.
        // Then: encoding failures are distinct from invalid selected values.
        for bytes in [b"{".as_slice(), b"{ }", b"{}\n"] {
            assert_eq!(
                decode_reset_coordinates(bytes),
                Err(ResetSelectionDecodeError::Encoding)
            );
        }
        for bytes in [br#"{}"#.as_slice(), br#"{"selected_coordinates":[]}"#,
            br#"{"selected_coordinates":[{"block_number":"00","intermediate_index":"1"}]}"#,
            br#"{"selected_coordinates":[{"block_number":0,"intermediate_index":"1"}]}"#,
            br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"1","other":null}]}"#,
            br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"1"},{"block_number":"0","intermediate_index":"1"}]}"#,
            br#"{"selected_coordinates":[{"block_number":"1","intermediate_index":"1"},{"block_number":"0","intermediate_index":"1"}]}"#] {
            assert_eq!(decode_reset_coordinates(bytes), Err(ResetSelectionDecodeError::Selection));
        }
    }
}
