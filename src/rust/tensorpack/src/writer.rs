//! Backend-free canonical in-memory `TensorPack` v1 encoding.

use super::{
    Binary32PayloadEncodeError, FILE_FLAGS, FILE_HEADER_BYTE_COUNT, MAGIC, MAJOR_VERSION,
    MINOR_VERSION, PAYLOAD_ALIGNMENT_BYTE_COUNT, RECORD_FLAGS, TENSOR_RECORD_HEADER_BYTE_COUNT,
    TensorPackError, TensorRecord, crc32_iso_hdlc,
};
use crate::element_data_type::element_data_type_code;

/// Encodes `f32` values into little-endian `TensorPack` binary32 payload bytes.
///
/// # Errors
///
/// Returns [`Binary32PayloadEncodeError::ByteCountOverflow`] when the byte length overflows
/// `usize`, or [`Binary32PayloadEncodeError::AllocationFailed`] when the payload buffer cannot be
/// reserved.
pub fn encode_binary32_payload(values: &[f32]) -> Result<Vec<u8>, Binary32PayloadEncodeError> {
    let byte_count = values
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or(Binary32PayloadEncodeError::ByteCountOverflow)?;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(byte_count)
        .map_err(|_| Binary32PayloadEncodeError::AllocationFailed)?;
    for value in values {
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(payload)
}

/// Encodes owned records into the sole canonical in-memory `TensorPack` v1 representation.
///
/// This function sorts records by unsigned name bytes and rejects duplicates. It does not publish
/// an artifact; create-once publication and its mandatory full reread remain an outer transaction.
///
/// # Errors
///
/// Returns [`TensorPackError`] when the complete record count or output extent cannot be represented,
/// duplicate names exist, or the preflighted output buffer cannot be reserved.
pub fn encode_tensorpack(mut records: Vec<TensorRecord>) -> Result<Vec<u8>, TensorPackError> {
    records.sort_unstable_by(|left, right| left.name().as_bytes().cmp(right.name().as_bytes()));
    if records
        .windows(2)
        .any(|pair| pair[0].name() == pair[1].name())
    {
        return Err(TensorPackError::DuplicateTensorName);
    }

    let tensor_count =
        u32::try_from(records.len()).map_err(|_| TensorPackError::TensorCountOverflow)?;
    let encoded_byte_count = checked_encoded_byte_count(&records)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(encoded_byte_count)
        .map_err(|_| TensorPackError::EncodedBufferAllocationFailed)?;

    write_file_header(&mut output, tensor_count);
    for record in &records {
        write_record(&mut output, record)?;
    }
    Ok(output)
}

fn checked_encoded_byte_count(records: &[TensorRecord]) -> Result<usize, TensorPackError> {
    let alignment = usize::try_from(PAYLOAD_ALIGNMENT_BYTE_COUNT)
        .map_err(|_| TensorPackError::EncodedByteCountOverflow)?;
    let mut byte_count = FILE_HEADER_BYTE_COUNT;
    for record in records {
        let dimension_byte_count = record
            .dimensions()
            .len()
            .checked_mul(size_of::<u64>())
            .ok_or(TensorPackError::EncodedByteCountOverflow)?;
        byte_count = byte_count
            .checked_add(TENSOR_RECORD_HEADER_BYTE_COUNT)
            .and_then(|value| value.checked_add(dimension_byte_count))
            .and_then(|value| value.checked_add(record.name().as_bytes().len()))
            .ok_or(TensorPackError::EncodedByteCountOverflow)?;
        byte_count = byte_count
            .checked_add(alignment_padding(byte_count, alignment))
            .and_then(|value| value.checked_add(record.payload().len()))
            .ok_or(TensorPackError::EncodedByteCountOverflow)?;
    }
    Ok(byte_count)
}

const fn alignment_padding(byte_count: usize, alignment: usize) -> usize {
    (alignment - byte_count % alignment) % alignment
}

fn write_file_header(output: &mut Vec<u8>, tensor_count: u32) {
    write_bytes(output, &MAGIC);
    write_u16(output, MAJOR_VERSION);
    write_u16(output, MINOR_VERSION);
    write_u32(output, tensor_count);
    write_u32(output, PAYLOAD_ALIGNMENT_BYTE_COUNT);
    write_u32(output, FILE_FLAGS);
}

fn write_record(output: &mut Vec<u8>, record: &TensorRecord) -> Result<(), TensorPackError> {
    let name_byte_count = u16::try_from(record.name().as_bytes().len()).map_err(|_| {
        TensorPackError::NameTooLong {
            byte_count: record.name().as_bytes().len(),
        }
    })?;
    let rank =
        u8::try_from(record.dimensions().len()).map_err(|_| TensorPackError::RankTooLarge {
            rank: record.dimensions().len(),
        })?;
    let payload_byte_count = u64::try_from(record.payload().len())
        .map_err(|_| TensorPackError::PayloadByteCountOverflow)?;

    write_u16(output, name_byte_count);
    output.push(element_data_type_code(record.data_type()));
    output.push(rank);
    write_u32(output, RECORD_FLAGS);
    write_u64(output, record.element_count());
    write_u64(output, payload_byte_count);
    write_u32(output, crc32_iso_hdlc(record.payload()));
    write_u32(output, 0);
    for &dimension in record.dimensions() {
        write_u64(output, dimension);
    }
    write_bytes(output, record.name().as_bytes());

    let alignment = usize::try_from(PAYLOAD_ALIGNMENT_BYTE_COUNT)
        .map_err(|_| TensorPackError::EncodedByteCountOverflow)?;
    let padding_byte_count = alignment_padding(output.len(), alignment);
    output.resize(
        output
            .len()
            .checked_add(padding_byte_count)
            .ok_or(TensorPackError::EncodedByteCountOverflow)?,
        0,
    );
    write_bytes(output, record.payload());
    Ok(())
}

fn write_bytes(output: &mut Vec<u8>, bytes: &[u8]) {
    output.extend_from_slice(bytes);
}

fn write_u16(output: &mut Vec<u8>, value: u16) {
    write_bytes(output, &value.to_le_bytes());
}

fn write_u32(output: &mut Vec<u8>, value: u32) {
    write_bytes(output, &value.to_le_bytes());
}

fn write_u64(output: &mut Vec<u8>, value: u64) {
    write_bytes(output, &value.to_le_bytes());
}

#[cfg(test)]
mod when_tensor_records_are_encoded {
    use kamerton_contracts::v1::ElementDataType;

    use super::{TensorPackError, TensorRecord, encode_tensorpack};
    use crate::TensorName;
    use crate::test_support::KNOWN_WIRE;

    #[test]
    fn should_match_frozen_wire_when_one_unsigned_byte_vector_is_encoded() {
        // Given: the independently frozen one-tensor TENSORPACK-001 known answer.
        let record = TensorName::parse("a").and_then(|name| {
            TensorRecord::new(
                name,
                ElementDataType::Unsigned8,
                vec![3],
                vec![0, 1, u8::MAX],
            )
        });

        // When: the Rust writer emits the canonical in-memory representation.
        let observed = record.and_then(|record| encode_tensorpack(vec![record]));

        // Then: every header, record, padding, checksum, and payload byte matches.
        assert_eq!(observed.as_deref(), Ok(KNOWN_WIRE.as_slice()));
    }

    #[test]
    fn should_match_frozen_header_when_no_records_are_encoded() {
        // Given: an empty canonical record collection.

        // When: the Rust writer emits its complete representation.
        let observed = encode_tensorpack(vec![]);

        // Then: only the exact zero-count v1 header is present.
        assert_eq!(
            observed.as_deref(),
            Ok(b"kamerton_tpk\0\0\0\0\x01\0\0\0\0\0\0\0\x40\0\0\0\0\0\0\0".as_slice())
        );
    }

    #[test]
    fn should_sort_records_when_input_order_is_descending() {
        // Given: two canonical records supplied in descending unsigned-byte order.
        let records = make_record("b", 1).and_then(|later| {
            make_record("a", 0)
                .map(|earlier| (vec![later.clone(), earlier.clone()], vec![earlier, later]))
        });

        // When: descending and ascending inputs are encoded independently.
        let observed = records.and_then(|(descending, ascending)| {
            encode_tensorpack(descending).and_then(|descending_bytes| {
                encode_tensorpack(ascending).map(|value| (descending_bytes, value))
            })
        });

        // Then: both inputs have the same sole canonical representation.
        assert!(matches!(observed, Ok((ref left, ref right)) if left == right));
    }

    #[test]
    fn should_refuse_collection_when_canonical_name_is_duplicated() {
        // Given: two distinct values with the same canonical tensor name.
        let records = make_record("a", 0)
            .and_then(|first| make_record("a", 1).map(|second| vec![first, second]));

        // When: the complete writer input is validated before emission.
        let observed = records.and_then(encode_tensorpack);

        // Then: duplicate names are refused rather than overwritten or emitted.
        assert_eq!(observed, Err(TensorPackError::DuplicateTensorName));
    }

    fn make_record(name: &str, payload: u8) -> Result<TensorRecord, TensorPackError> {
        TensorName::parse(name).and_then(|name| {
            TensorRecord::new(name, ElementDataType::Unsigned8, vec![1], vec![payload])
        })
    }
}
