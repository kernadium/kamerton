//! Backend-free closed value representation of sorted complete frozen cohort ordinals.

use super::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};

#[cfg(test)]
mod when_freeze_leaf_is_decoded_tests;

/// Closed freeze-leaf representation failure, without an engine exit policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FreezeLeafDecodeError {
    /// JSON encoding or exact canonical byte representation differs.
    Encoding,
    /// The closed object, array, or canonical unsigned decimal differs.
    Selection,
}

/// Decodes the current canonical request-local leaf without selecting a model layout.
///
/// # Errors
/// Rejects malformed/noncanonical JSON or anything outside the one-field decimal-string leaf.
pub fn decode_freeze_ordinals(bytes: &[u8]) -> Result<Vec<u64>, FreezeLeafDecodeError> {
    let value = parse_json(bytes).map_err(|_| FreezeLeafDecodeError::Encoding)?;
    if canonicalize_protocol_json(&value).ok().as_deref() != Some(bytes) {
        return Err(FreezeLeafDecodeError::Encoding);
    }
    let Some([(name, ProtocolJsonValue::Array(items))]) = value.object_members() else {
        return Err(FreezeLeafDecodeError::Selection);
    };
    if name.as_ref() != "frozen_cohort_ordinals" {
        return Err(FreezeLeafDecodeError::Selection);
    }
    items
        .iter()
        .map(|item| {
            let ProtocolJsonValue::String(text) = item else {
                return Err(FreezeLeafDecodeError::Selection);
            };
            let ordinal = text
                .parse::<u64>()
                .map_err(|_| FreezeLeafDecodeError::Selection)?;
            if ordinal.to_string() != text.as_ref() {
                return Err(FreezeLeafDecodeError::Selection);
            }
            Ok(ordinal)
        })
        .collect()
}

/// Representation refusal; graph-layout selection and public exit policy remain engine-owned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CohortFreezeSelectionError {
    /// Ordinals are out of range, duplicated, or not strictly increasing.
    InvalidSelection,
    /// The complete immutable selection could not be reserved.
    AllocationFailed,
}

/// A sorted unique ordinal set bounded by an explicitly supplied cohort count.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CohortFreezeSelection {
    cohort_count: u64,
    ordinals: Box<[u64]>,
}

impl CohortFreezeSelection {
    /// Validates and copies a complete selection, without deriving any model layout.
    ///
    /// # Errors
    /// Refuses an invalid ordinal set or failed complete allocation.
    pub fn new(cohort_count: u64, ordinals: &[u64]) -> Result<Self, CohortFreezeSelectionError> {
        if ordinals.iter().any(|ordinal| *ordinal >= cohort_count)
            || !ordinals.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(CohortFreezeSelectionError::InvalidSelection);
        }
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(ordinals.len())
            .map_err(|_| CohortFreezeSelectionError::AllocationFailed)?;
        owned.extend_from_slice(ordinals);
        Ok(Self {
            cohort_count,
            ordinals: owned.into_boxed_slice(),
        })
    }

    /// Returns the explicit exclusive ordinal bound.
    #[must_use]
    pub const fn cohort_count(&self) -> u64 {
        self.cohort_count
    }

    /// Returns the canonical sorted ordinal set.
    #[must_use]
    pub fn ordinals(&self) -> &[u64] {
        &self.ordinals
    }

    /// Tests membership only inside the explicitly admitted bound.
    ///
    /// # Errors
    /// Refuses an ordinal outside the value's bound.
    pub fn is_frozen(&self, ordinal: u64) -> Result<bool, CohortFreezeSelectionError> {
        if ordinal >= self.cohort_count {
            return Err(CohortFreezeSelectionError::InvalidSelection);
        }
        Ok(self.ordinals.binary_search(&ordinal).is_ok())
    }
}
