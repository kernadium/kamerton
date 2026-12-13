//! Closed physical inventory claims in the unconsumed sibling of a backward producer report.
//! This authenticates representation only: without payload bytes it exposes no numerical evidence.
use super::{apply_inputs::is_canonical_decimal, operation_failure::OperationFailure};
use kamerton_contracts::v1::{ProtocolJsonValue, TensorShape};
use kamerton_tensorpack::{
    FILE_HEADER_BYTE_COUNT, PAYLOAD_ALIGNMENT_BYTE_COUNT, TENSOR_RECORD_HEADER_BYTE_COUNT,
    TensorName,
};

pub(super) fn validate(
    value: &ProtocolJsonValue,
    byte_count: &str,
    role: &str,
) -> Result<(), OperationFailure> {
    let ProtocolJsonValue::Array(rows) = value else {
        return Err(OperationFailure::io("sibling records are not an array"));
    };
    let mut offset = FILE_HEADER_BYTE_COUNT as u64;
    let mut prior = None;
    for row in rows {
        let (name, shape, width) = representation(row, role)?;
        if prior.is_some_and(|prior: &str| prior >= name) {
            return Err(OperationFailure::io(
                "sibling records are not uniquely ordered",
            ));
        }
        prior = Some(name);
        offset = next_extent(row, offset, name, &shape, width)?;
    }
    if !is_canonical_decimal(byte_count) || byte_count.parse::<u64>().ok() != Some(offset) {
        return Err(OperationFailure::io(
            "sibling complete payload extent differs",
        ));
    }
    Ok(())
}

fn next_extent(
    row: &ProtocolJsonValue,
    mut offset: u64,
    name: &str,
    shape: &TensorShape,
    width: u64,
) -> Result<u64, OperationFailure> {
    let header = (TENSOR_RECORD_HEADER_BYTE_COUNT as u64)
        .checked_add(name.len() as u64)
        .and_then(|header| header.checked_add((shape.rank() * 8) as u64))
        .ok_or_else(|| OperationFailure::io("sibling record header overflow"))?;
    offset = offset
        .checked_add(header)
        .ok_or_else(|| OperationFailure::io("sibling record offset overflow"))?;
    let alignment = PAYLOAD_ALIGNMENT_BYTE_COUNT as u64;
    offset = offset
        .checked_add((alignment - offset % alignment) % alignment)
        .ok_or_else(|| OperationFailure::io("sibling record alignment overflow"))?;
    let count = shape
        .element_count()
        .checked_mul(width)
        .ok_or_else(|| OperationFailure::io("sibling payload extent overflow"))?;
    if decimal(row.object_member("payload_offset_bytes"))? != offset
        || decimal(row.object_member("payload_byte_count"))? != count
    {
        return Err(OperationFailure::io(
            "sibling physical record extent differs",
        ));
    }
    offset = offset
        .checked_add(count)
        .ok_or_else(|| OperationFailure::io("sibling payload end overflow"))?;
    Ok(offset)
}

fn representation<'a>(
    row: &'a ProtocolJsonValue,
    role: &str,
) -> Result<(&'a str, TensorShape, u64), OperationFailure> {
    if row.object_members().map(<[_]>::len) != Some(5) {
        return Err(OperationFailure::io("sibling record is not closed"));
    }
    let Some(name) = row.string_member("name") else {
        return Err(OperationFailure::io("sibling record name absent"));
    };
    TensorName::parse(name).map_err(OperationFailure::io)?;
    let width = width(row.object_member("dtype_code"), role)?;
    let Some(ProtocolJsonValue::Array(dimensions)) = row.object_member("shape_dimensions") else {
        return Err(OperationFailure::io("sibling dimensions absent"));
    };
    let dimensions = dimensions
        .iter()
        .map(|dimension| decimal(Some(dimension)))
        .collect::<Result<Vec<_>, _>>()?;
    let shape = TensorShape::new(&dimensions).map_err(OperationFailure::io)?;
    Ok((name, shape, width))
}

fn width(value: Option<&ProtocolJsonValue>, role: &str) -> Result<u64, OperationFailure> {
    Ok(match value {
        Some(ProtocolJsonValue::Number(code)) if code.as_ref() == "1" => 4,
        Some(ProtocolJsonValue::Number(code))
            if code.as_ref() == "4" && role == "diagnostic_capture" =>
        {
            2
        }
        Some(ProtocolJsonValue::Number(code))
            if code.as_ref() == "5" && role == "diagnostic_capture" =>
        {
            1
        }
        _ => return Err(OperationFailure::io("sibling record dtype differs")),
    })
}

fn decimal(value: Option<&ProtocolJsonValue>) -> Result<u64, OperationFailure> {
    let Some(ProtocolJsonValue::String(text)) = value else {
        return Err(OperationFailure::io(
            "sibling extent is not a decimal string",
        ));
    };
    if !is_canonical_decimal(text) {
        return Err(OperationFailure::io("sibling extent is not canonical"));
    }
    text.parse().map_err(OperationFailure::io)
}
