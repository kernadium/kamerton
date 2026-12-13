//! Authentication-first bounded reader for canonical `TensorPack` v1 bytes.

use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time};

use super::{
    Binary32PayloadDecodeError, FILE_FLAGS, FILE_HEADER_BYTE_COUNT, MAGIC, MAJOR_VERSION,
    MAXIMUM_NAME_BYTE_COUNT, MAXIMUM_RANK, MINOR_VERSION, PAYLOAD_ALIGNMENT_BYTE_COUNT,
    RECORD_FLAGS, TENSOR_RECORD_HEADER_BYTE_COUNT, TensorName, TensorPackError,
    TensorPackResourceBudget, TensorRecord, crc32_iso_hdlc,
};
use crate::element_data_type::parse_element_data_type;

/// Decodes little-endian `TensorPack` binary32 payload bytes into `f32` values.
///
/// # Errors
///
/// Returns [`Binary32PayloadDecodeError::UnalignedByteCount`] when the payload byte count is not
/// four-byte aligned, or [`Binary32PayloadDecodeError::AllocationFailed`] when the output buffer
/// cannot be reserved.
pub fn decode_binary32_payload(bytes: &[u8]) -> Result<Vec<f32>, Binary32PayloadDecodeError> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(Binary32PayloadDecodeError::UnalignedByteCount);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(chunks.len())
        .map_err(|_| Binary32PayloadDecodeError::AllocationFailed)?;
    for chunk in chunks {
        values.push(f32::from_bits(u32::from_le_bytes(*chunk)));
    }
    Ok(values)
}

/// Computes the required lowercase SHA-256 identity for complete TensorPack bytes.
#[must_use]
pub fn tensorpack_sha256(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

/// Authenticates and strictly decodes every canonical TensorPack record.
///
/// # Errors
///
/// Returns [`TensorPackError`] before exposing records when authentication, a resource budget,
/// canonical wire validation, a checksum, or owned-buffer allocation fails.
pub fn decode_tensorpack(
    bytes: &[u8],
    expected_sha256: &str,
    resource_budget: TensorPackResourceBudget,
) -> Result<Vec<TensorRecord>, TensorPackError> {
    decode(bytes, expected_sha256, resource_budget, None)
}

/// Returns one named record only after authenticating and validating the complete file.
///
/// # Errors
///
/// Returns [`TensorPackError`] for the same failures as [`decode_tensorpack`] or when the requested
/// canonical name is absent.
pub fn read_tensorpack_record(
    bytes: &[u8],
    name: &TensorName,
    expected_sha256: &str,
    resource_budget: TensorPackResourceBudget,
) -> Result<TensorRecord, TensorPackError> {
    decode(bytes, expected_sha256, resource_budget, Some(name))?
        .pop()
        .ok_or(TensorPackError::RequestedTensorMissing)
}

fn decode(
    bytes: &[u8],
    expected_sha256: &str,
    resource_budget: TensorPackResourceBudget,
    requested_name: Option<&TensorName>,
) -> Result<Vec<TensorRecord>, TensorPackError> {
    authenticate(bytes, expected_sha256, resource_budget)?;
    let tensor_count = parse_file_header(bytes, resource_budget)?;
    let mut reader = Reader::new(bytes, resource_budget, requested_name);
    let retained_capacity = if requested_name.is_some() {
        1
    } else {
        tensor_count as usize
    };
    let mut retained = Vec::new();
    retained
        .try_reserve_exact(retained_capacity)
        .map_err(|_| TensorPackError::DecodedBufferAllocationFailed)?;
    for _ in 0..tensor_count {
        if let Some(record) = reader.record()? {
            retained.push(record);
        }
    }
    if reader.offset != bytes.len() {
        return Err(invalid("trailing bytes after declared tensors"));
    }
    Ok(retained)
}

fn authenticate(
    bytes: &[u8],
    expected_sha256: &str,
    resource_budget: TensorPackResourceBudget,
) -> Result<(), TensorPackError> {
    if !is_lowercase_sha256_hex(expected_sha256) {
        return Err(TensorPackError::InvalidExpectedSha256);
    }
    let byte_count =
        u64::try_from(bytes.len()).map_err(|_| TensorPackError::FileResourceBudgetExceeded)?;
    if byte_count > resource_budget.maximum_file_byte_count() {
        return Err(TensorPackError::FileResourceBudgetExceeded);
    }
    let observed = tensorpack_sha256(bytes);
    if !sha256_hex_eq_constant_time(&observed, expected_sha256) {
        return Err(TensorPackError::CompleteFileSha256Mismatch);
    }
    Ok(())
}

fn parse_file_header(
    bytes: &[u8],
    resource_budget: TensorPackResourceBudget,
) -> Result<u32, TensorPackError> {
    if bytes.len() < FILE_HEADER_BYTE_COUNT {
        return Err(invalid("truncated file header"));
    }
    let header = &bytes[..FILE_HEADER_BYTE_COUNT];
    let tensor_count = read_u32(header, 20);
    let identity_is_valid = header[..16] == MAGIC
        && read_u16(header, 16) == MAJOR_VERSION
        && read_u16(header, 18) == MINOR_VERSION
        && read_u32(header, 24) == PAYLOAD_ALIGNMENT_BYTE_COUNT
        && read_u32(header, 28) == FILE_FLAGS;
    if !identity_is_valid {
        return Err(invalid("magic, version, alignment, or file flags"));
    }
    if tensor_count > resource_budget.maximum_tensor_count() {
        return Err(TensorPackError::TensorCountResourceBudgetExceeded);
    }
    Ok(tensor_count)
}

struct RecordHeader {
    name_byte_count: usize,
    data_type: ElementDataType,
    rank: usize,
    element_count: u64,
    payload_byte_count: u64,
    payload_crc32: u32,
}

struct Reader<'bytes, 'name> {
    bytes: &'bytes [u8],
    budget: TensorPackResourceBudget,
    requested_name: Option<&'name TensorName>,
    offset: usize,
    previous_name: Option<&'bytes [u8]>,
    total_payload_byte_count: u64,
}

impl<'bytes, 'name> Reader<'bytes, 'name> {
    const fn new(
        bytes: &'bytes [u8],
        budget: TensorPackResourceBudget,
        requested_name: Option<&'name TensorName>,
    ) -> Self {
        Self {
            bytes,
            budget,
            requested_name,
            offset: FILE_HEADER_BYTE_COUNT,
            previous_name: None,
            total_payload_byte_count: 0,
        }
    }

    fn record(&mut self) -> Result<Option<TensorRecord>, TensorPackError> {
        let header = self.record_header()?;
        let dimensions = self.shape(&header)?;
        let name = self.name(header.name_byte_count)?;
        self.consume_padding()?;
        let retain = !self
            .requested_name
            .is_some_and(|requested| requested != &name);
        let payload = self.payload(header.payload_byte_count, header.payload_crc32, retain)?;
        let Some(payload) = payload else {
            return Ok(None);
        };
        TensorRecord::new(name, header.data_type, dimensions, payload)
            .map(Some)
            .map_err(|_| invalid("decoded record does not satisfy its typed value contract"))
    }

    fn record_header(&mut self) -> Result<RecordHeader, TensorPackError> {
        let header = self.take(TENSOR_RECORD_HEADER_BYTE_COUNT, "tensor record header")?;
        let name_byte_count = usize::from(read_u16(header, 0));
        let data_type = parse_element_data_type(header[2])?;
        let rank = usize::from(header[3]);
        if !(1..=MAXIMUM_NAME_BYTE_COUNT).contains(&name_byte_count)
            || rank > MAXIMUM_RANK
            || read_u32(header, 4) != RECORD_FLAGS
            || read_u32(header, 28) != 0
        {
            return Err(invalid("name count, flags, reserved bits, or rank"));
        }
        Ok(RecordHeader {
            name_byte_count,
            data_type,
            rank,
            element_count: read_u64(header, 8),
            payload_byte_count: read_u64(header, 16),
            payload_crc32: read_u32(header, 24),
        })
    }

    fn shape(&mut self, header: &RecordHeader) -> Result<Vec<u64>, TensorPackError> {
        let byte_count = header
            .rank
            .checked_mul(size_of::<u64>())
            .ok_or_else(|| invalid("shape byte count overflows usize"))?;
        let encoded = self.take(byte_count, "shape dimensions")?;
        let mut dimensions = Vec::new();
        dimensions
            .try_reserve_exact(header.rank)
            .map_err(|_| TensorPackError::DecodedBufferAllocationFailed)?;
        let mut element_count = 1_u64;
        for offset in (0..byte_count).step_by(8) {
            let dimension = read_u64(encoded, offset);
            if dimension == 0 {
                return Err(invalid("non-scalar dimension is zero"));
            }
            element_count = element_count
                .checked_mul(dimension)
                .ok_or_else(|| invalid("shape element count overflows u64"))?;
            dimensions.push(dimension);
        }
        let expected_payload = element_count
            .checked_mul(header.data_type.byte_count())
            .ok_or_else(|| invalid("shape payload extent overflows u64"))?;
        if element_count != header.element_count || expected_payload != header.payload_byte_count {
            return Err(invalid(
                "element or payload count does not match shape and dtype",
            ));
        }
        Ok(dimensions)
    }

    fn name(&mut self, byte_count: usize) -> Result<TensorName, TensorPackError> {
        let encoded = self.take(byte_count, "tensor name")?;
        let text = std::str::from_utf8(encoded).map_err(|_| invalid("tensor name is not UTF-8"))?;
        let name =
            TensorName::parse(text).map_err(|_| invalid("tensor name grammar is invalid"))?;
        if self
            .previous_name
            .is_some_and(|previous| encoded <= previous)
        {
            return Err(invalid("tensor names are not in strict ascending order"));
        }
        self.previous_name = Some(encoded);
        Ok(name)
    }

    fn consume_padding(&mut self) -> Result<(), TensorPackError> {
        let alignment = usize::try_from(PAYLOAD_ALIGNMENT_BYTE_COUNT)
            .map_err(|_| invalid("payload alignment is unrepresentable"))?;
        let byte_count = (alignment - self.offset % alignment) % alignment;
        if self
            .take(byte_count, "payload padding")?
            .iter()
            .any(|byte| *byte != 0)
        {
            return Err(invalid("payload padding is nonzero"));
        }
        Ok(())
    }

    fn payload(
        &mut self,
        byte_count: u64,
        expected_crc32: u32,
        retain: bool,
    ) -> Result<Option<Vec<u8>>, TensorPackError> {
        self.total_payload_byte_count = self
            .total_payload_byte_count
            .checked_add(byte_count)
            .ok_or(TensorPackError::PayloadResourceBudgetExceeded)?;
        if self.total_payload_byte_count > self.budget.maximum_total_payload_byte_count() {
            return Err(TensorPackError::PayloadResourceBudgetExceeded);
        }
        let byte_count = usize::try_from(byte_count)
            .map_err(|_| invalid("payload extent is unrepresentable"))?;
        let encoded = self.take(byte_count, "tensor payload")?;
        if crc32_iso_hdlc(encoded) != expected_crc32 {
            return Err(invalid("payload CRC-32/ISO-HDLC mismatch"));
        }
        if !retain {
            return Ok(None);
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(byte_count)
            .map_err(|_| TensorPackError::DecodedBufferAllocationFailed)?;
        payload.extend_from_slice(encoded);
        Ok(Some(payload))
    }

    fn take(
        &mut self,
        byte_count: usize,
        role: &'static str,
    ) -> Result<&'bytes [u8], TensorPackError> {
        let Some(end) = self.offset.checked_add(byte_count) else {
            return Err(invalid(role));
        };
        let Some(value) = self.bytes.get(self.offset..end) else {
            return Err(invalid(role));
        };
        self.offset = end;
        Ok(value)
    }
}

const fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

const fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

const fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

const fn invalid(reason: &'static str) -> TensorPackError {
    TensorPackError::InvalidFormat { reason }
}
