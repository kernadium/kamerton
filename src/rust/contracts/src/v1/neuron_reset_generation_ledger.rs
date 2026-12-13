//! Closed backend-free representation and codec for the OPT-AGE-001 reset-continuity ledger.

use core::fmt;

use kamerton_cryptography::is_lowercase_sha256_hex;

mod cursor;
use cursor::LedgerCursor;

const LEDGER_PREFIX: &[u8] = b"{\"initialization_event_identity_sha256\":";
const ENTRIES_PREFIX: &[u8] = b",\"neuron_reset_generation_entries\":[";
const ENTRY_PREFIX: &[u8] = b"{\"block_number\":";
const ENTRY_MIDDLE: &[u8] = b",\"intermediate_index\":";
const GENERATION_PREFIX: &[u8] = b",\"neuron_reset_generation\":";
const LEDGER_SUFFIX: &[u8] = b"],\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}";

/// Largest complete PRNG-001 neuron reset generation.
pub const MAXIMUM_NEURON_RESET_GENERATION: u32 = 30_023_997;

/// One backend-free coordinate and positive committed reset generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NeuronResetGenerationEntry {
    block_number: u64,
    intermediate_index: u64,
    neuron_reset_generation: u32,
}

impl NeuronResetGenerationEntry {
    /// Constructs one syntactically valid entry; engine owners retain plan-bound validation.
    ///
    /// # Errors
    ///
    /// Returns [`NeuronResetGenerationLedgerError::InvalidLedger`] outside the PRNG-001 domain.
    pub fn new(
        block_number: u64,
        intermediate_index: u64,
        neuron_reset_generation: u32,
    ) -> Result<Self, NeuronResetGenerationLedgerError> {
        if !(1..=MAXIMUM_NEURON_RESET_GENERATION).contains(&neuron_reset_generation) {
            return Err(NeuronResetGenerationLedgerError::InvalidLedger);
        }
        Ok(Self {
            block_number,
            intermediate_index,
            neuron_reset_generation,
        })
    }

    /// Returns the zero-based transformer-block coordinate.
    #[must_use]
    pub const fn block_number(self) -> u64 {
        self.block_number
    }

    /// Returns the zero-based intermediate-channel coordinate.
    #[must_use]
    pub const fn intermediate_index(self) -> u64 {
        self.intermediate_index
    }

    /// Returns the positive committed reset generation.
    #[must_use]
    pub const fn neuron_reset_generation(self) -> u32 {
        self.neuron_reset_generation
    }
}

/// Immutable canonical sparse ledger representation, independent of engine transition policy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NeuronResetGenerationLedger {
    initialization_event_identity_sha256: String,
    entries: Vec<NeuronResetGenerationEntry>,
}

impl NeuronResetGenerationLedger {
    /// Captures one lowercase lineage identity and strictly sorted, coordinate-unique entry set.
    ///
    /// # Errors
    ///
    /// Returns a typed canonical-form or allocation refusal.
    pub fn new(
        initialization_event_identity_sha256: &str,
        entries: Vec<NeuronResetGenerationEntry>,
    ) -> Result<Self, NeuronResetGenerationLedgerError> {
        if !is_lowercase_sha256_hex(initialization_event_identity_sha256)
            || !entries
                .windows(2)
                .all(|pair| strictly_after(pair[0], pair[1]))
        {
            return Err(NeuronResetGenerationLedgerError::InvalidLedger);
        }
        Ok(Self {
            initialization_event_identity_sha256: copy_text(initialization_event_identity_sha256)?,
            entries,
        })
    }

    /// Constructs the sole empty root for one caller-authenticated initialization event.
    ///
    /// # Errors
    ///
    /// Returns a typed canonical-form or allocation refusal.
    pub fn root(
        initialization_event_identity_sha256: &str,
    ) -> Result<Self, NeuronResetGenerationLedgerError> {
        Self::new(initialization_event_identity_sha256, Vec::new())
    }

    /// Returns the initialization-event identity anchoring this lineage.
    #[must_use]
    pub fn initialization_event_identity_sha256(&self) -> &str {
        &self.initialization_event_identity_sha256
    }

    /// Returns the immutable numerically sorted sparse entries.
    #[must_use]
    pub fn entries(&self) -> &[NeuronResetGenerationEntry] {
        &self.entries
    }
}

/// One refusal before a canonical ledger value or byte string becomes observable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NeuronResetGenerationLedgerError {
    /// Identity, generation, order, or closed wire grammar is invalid.
    InvalidLedger,
    /// Exact wire-size arithmetic overflowed.
    ExtentOverflow,
    /// Complete private output storage could not be reserved.
    AllocationFailed,
}

impl fmt::Display for NeuronResetGenerationLedgerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidLedger => "neuron-reset-generation ledger is not canonical",
            Self::ExtentOverflow => "neuron-reset-generation ledger extent overflowed",
            Self::AllocationFailed => "neuron-reset-generation ledger allocation failed",
        })
    }
}

impl std::error::Error for NeuronResetGenerationLedgerError {}

/// Encodes the exact closed OPT-AGE-001 ledger JSON without engine-owned coordinate policy.
///
/// # Errors
///
/// Returns a typed canonical-form, extent, or allocation refusal.
pub fn encode_neuron_reset_generation_ledger(
    ledger: &NeuronResetGenerationLedger,
) -> Result<Vec<u8>, NeuronResetGenerationLedgerError> {
    let measured = neuron_reset_generation_ledger_byte_count(ledger)?;
    let capacity = usize::try_from(measured)
        .map_err(|_error| NeuronResetGenerationLedgerError::ExtentOverflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|_error| NeuronResetGenerationLedgerError::AllocationFailed)?;
    append(&mut bytes, LEDGER_PREFIX);
    append_quoted(&mut bytes, ledger.initialization_event_identity_sha256());
    append(&mut bytes, ENTRIES_PREFIX);
    for (index, entry) in ledger.entries().iter().enumerate() {
        if index != 0 {
            bytes.push(b',');
        }
        append_entry(&mut bytes, *entry);
    }
    append(&mut bytes, LEDGER_SUFFIX);
    if bytes.len() != capacity {
        return Err(NeuronResetGenerationLedgerError::ExtentOverflow);
    }
    Ok(bytes)
}

/// Decodes only the closed ledger grammar; engine owners must still validate plan coordinates.
///
/// # Errors
///
/// Returns a typed canonical-form, extent, or allocation refusal.
pub fn decode_neuron_reset_generation_ledger(
    bytes: &[u8],
) -> Result<NeuronResetGenerationLedger, NeuronResetGenerationLedgerError> {
    let parsed = parse_ledger(bytes).map_err(map_parse_error)?;
    if encode_neuron_reset_generation_ledger(&parsed)? != bytes {
        return Err(NeuronResetGenerationLedgerError::InvalidLedger);
    }
    Ok(parsed)
}

/// Returns the exact encoded extent for one already-canonical ledger value.
///
/// # Errors
///
/// Returns [`NeuronResetGenerationLedgerError::ExtentOverflow`] on checked-arithmetic failure.
pub fn neuron_reset_generation_ledger_byte_count(
    ledger: &NeuronResetGenerationLedger,
) -> Result<u64, NeuronResetGenerationLedgerError> {
    let mut count = fixed_ledger_byte_count()?;
    for (index, entry) in ledger.entries().iter().enumerate() {
        let entry_count = entry_byte_count(*entry)?;
        count = count
            .checked_add(u64::from(index != 0))
            .and_then(|value| value.checked_add(entry_count))
            .ok_or(NeuronResetGenerationLedgerError::ExtentOverflow)?;
    }
    Ok(count)
}

/// Returns the largest exact ledger extent for one positive model block/intermediate layout.
///
/// # Errors
///
/// Returns a typed invalid-domain or checked-arithmetic refusal.
pub fn maximum_neuron_reset_generation_ledger_byte_count(
    block_count: u64,
    intermediate_width: u64,
) -> Result<u64, NeuronResetGenerationLedgerError> {
    if block_count == 0 || intermediate_width == 0 {
        return Err(NeuronResetGenerationLedgerError::InvalidLedger);
    }
    let entry_count = block_count
        .checked_mul(intermediate_width)
        .ok_or(NeuronResetGenerationLedgerError::ExtentOverflow)?;
    let entry_size = entry_fixed_byte_count()?
        .checked_add(decimal_digit_count(block_count - 1))
        .and_then(|value| value.checked_add(decimal_digit_count(intermediate_width - 1)))
        .and_then(|value| {
            value.checked_add(decimal_digit_count(u64::from(
                MAXIMUM_NEURON_RESET_GENERATION,
            )))
        })
        .ok_or(NeuronResetGenerationLedgerError::ExtentOverflow)?;
    fixed_ledger_byte_count()?
        .checked_add(
            entry_count
                .checked_mul(entry_size)
                .ok_or(NeuronResetGenerationLedgerError::ExtentOverflow)?,
        )
        .and_then(|value| value.checked_add(entry_count.saturating_sub(1)))
        .ok_or(NeuronResetGenerationLedgerError::ExtentOverflow)
}

fn parse_ledger(
    bytes: &[u8],
) -> Result<NeuronResetGenerationLedger, NeuronResetGenerationLedgerError> {
    let mut cursor = LedgerCursor::new(bytes);
    cursor.expect(LEDGER_PREFIX)?;
    let initialization_identity = cursor.read_sha256()?;
    cursor.expect(ENTRIES_PREFIX)?;
    let minimum_entry_byte_count = entry_fixed_byte_count()?
        .checked_add(3)
        .ok_or(NeuronResetGenerationLedgerError::ExtentOverflow)?;
    let maximum_entry_count = u64::try_from(bytes.len())
        .map_err(|_error| NeuronResetGenerationLedgerError::ExtentOverflow)?
        / minimum_entry_byte_count;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(
            usize::try_from(maximum_entry_count)
                .map_err(|_error| NeuronResetGenerationLedgerError::ExtentOverflow)?,
        )
        .map_err(|_error| NeuronResetGenerationLedgerError::AllocationFailed)?;
    while !cursor.next_is(b']') {
        if !entries.is_empty() {
            cursor.expect(b",")?;
        }
        entries.push(parse_entry(&mut cursor)?);
    }
    cursor.expect(LEDGER_SUFFIX)?;
    cursor.finish()?;
    NeuronResetGenerationLedger::new(initialization_identity, entries)
}

fn parse_entry(
    cursor: &mut LedgerCursor<'_>,
) -> Result<NeuronResetGenerationEntry, NeuronResetGenerationLedgerError> {
    cursor.expect(ENTRY_PREFIX)?;
    let block_number = cursor.read_quoted_u64(u64::MAX)?;
    cursor.expect(ENTRY_MIDDLE)?;
    let intermediate_index = cursor.read_quoted_u64(u64::MAX)?;
    cursor.expect(GENERATION_PREFIX)?;
    let generation = cursor.read_u32(MAXIMUM_NEURON_RESET_GENERATION)?;
    cursor.expect(b"}")?;
    NeuronResetGenerationEntry::new(block_number, intermediate_index, generation)
}

fn append_entry(bytes: &mut Vec<u8>, entry: NeuronResetGenerationEntry) {
    append(bytes, ENTRY_PREFIX);
    append_quoted_decimal(bytes, entry.block_number());
    append(bytes, ENTRY_MIDDLE);
    append_quoted_decimal(bytes, entry.intermediate_index());
    append(bytes, GENERATION_PREFIX);
    append_decimal(bytes, u64::from(entry.neuron_reset_generation()));
    bytes.push(b'}');
}

fn fixed_ledger_byte_count() -> Result<u64, NeuronResetGenerationLedgerError> {
    sum_lengths(&[
        LEDGER_PREFIX.len(),
        2,
        64,
        ENTRIES_PREFIX.len(),
        LEDGER_SUFFIX.len(),
    ])
}

fn entry_byte_count(
    entry: NeuronResetGenerationEntry,
) -> Result<u64, NeuronResetGenerationLedgerError> {
    entry_fixed_byte_count()?
        .checked_add(decimal_digit_count(entry.block_number()))
        .and_then(|value| value.checked_add(decimal_digit_count(entry.intermediate_index())))
        .and_then(|value| {
            value.checked_add(decimal_digit_count(u64::from(
                entry.neuron_reset_generation(),
            )))
        })
        .ok_or(NeuronResetGenerationLedgerError::ExtentOverflow)
}

fn entry_fixed_byte_count() -> Result<u64, NeuronResetGenerationLedgerError> {
    sum_lengths(&[
        ENTRY_PREFIX.len(),
        ENTRY_MIDDLE.len(),
        GENERATION_PREFIX.len(),
        4,
        1,
    ])
}

fn sum_lengths(lengths: &[usize]) -> Result<u64, NeuronResetGenerationLedgerError> {
    lengths.iter().try_fold(0_u64, |total, length| {
        total
            .checked_add(
                u64::try_from(*length)
                    .map_err(|_error| NeuronResetGenerationLedgerError::ExtentOverflow)?,
            )
            .ok_or(NeuronResetGenerationLedgerError::ExtentOverflow)
    })
}

const fn decimal_digit_count(mut value: u64) -> u64 {
    let mut count = 1;
    while value >= 10 {
        value /= 10;
        count += 1;
    }
    count
}

fn append_quoted(bytes: &mut Vec<u8>, value: &str) {
    bytes.push(b'"');
    append(bytes, value.as_bytes());
    bytes.push(b'"');
}

fn append_quoted_decimal(bytes: &mut Vec<u8>, value: u64) {
    bytes.push(b'"');
    append_decimal(bytes, value);
    bytes.push(b'"');
}

use super::append_unsigned_decimal as append_decimal;

fn append(bytes: &mut Vec<u8>, value: &[u8]) {
    bytes.extend_from_slice(value);
}

fn strictly_after(
    prior: NeuronResetGenerationEntry,
    candidate: NeuronResetGenerationEntry,
) -> bool {
    candidate.block_number > prior.block_number
        || (candidate.block_number == prior.block_number
            && candidate.intermediate_index > prior.intermediate_index)
}

fn copy_text(value: &str) -> Result<String, NeuronResetGenerationLedgerError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| NeuronResetGenerationLedgerError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}

fn map_parse_error(error: NeuronResetGenerationLedgerError) -> NeuronResetGenerationLedgerError {
    match error {
        NeuronResetGenerationLedgerError::AllocationFailed
        | NeuronResetGenerationLedgerError::ExtentOverflow => error,
        NeuronResetGenerationLedgerError::InvalidLedger => {
            NeuronResetGenerationLedgerError::InvalidLedger
        }
    }
}

#[cfg(test)]
#[path = "neuron_reset_generation_ledger/tests.rs"]
mod when_neuron_reset_generation_ledger_is_encoded_tests;
