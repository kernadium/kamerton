//! rust_cubecl-owned immutable activation-cache identity and ordered invocation records.

use kamerton_contracts::v1::is_valid_execution_identifier;

use super::{CubeClGraphForwardError, CubeClParameterGenerationId};

/// One engine-owned cache bound to an exact parameter generation and input batch.
///
/// The tensor-bearing forward state is private to the engine. This public view exposes only the
/// authentication and ordered-record extent needed to inspect the one-use lifecycle; it has no
/// mutation or serialization surface.
#[derive(Debug)]
pub struct CubeClActivationCache {
    parameter_generation_id: String,
    batch_identity: String,
    invocation_identities: Box<[String]>,
    remaining_record_count: usize,
}

impl CubeClActivationCache {
    /// Returns the exact bound parameter-generation identity.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }

    /// Returns the exact bound input-batch identity.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.batch_identity
    }

    pub(super) fn len(&self) -> usize {
        self.invocation_identities.len()
    }

    pub(super) fn consume(&mut self, expected_identity: &str) -> bool {
        let Some(next_index) = self.remaining_record_count.checked_sub(1) else {
            return false;
        };
        if self.invocation_identities[next_index] != expected_identity {
            return false;
        }
        self.remaining_record_count = next_index;
        true
    }

    pub(super) const fn is_consumed(&self) -> bool {
        self.remaining_record_count == 0
    }

    pub(super) const fn remaining(&self) -> usize {
        self.remaining_record_count
    }

    /// Returns the ordered forward invocation identities this authority binds.
    pub(super) fn invocation_identities(&self) -> &[String] {
        &self.invocation_identities
    }

    /// Rebuilds one unconsumed authority from validated persisted identities.
    pub(super) fn restored(
        parameter_generation_id: &str,
        batch_identity: &str,
        invocation_identities: Vec<String>,
    ) -> Self {
        let remaining_record_count = invocation_identities.len();
        Self {
            parameter_generation_id: parameter_generation_id.to_owned(),
            batch_identity: batch_identity.to_owned(),
            invocation_identities: invocation_identities.into_boxed_slice(),
            remaining_record_count,
        }
    }
}

pub(super) struct ActivationCacheBuilder {
    parameter_generation_id: String,
    batch_identity: String,
    invocation_identities: Vec<String>,
}

impl ActivationCacheBuilder {
    pub(super) fn new(
        parameter_generation_id: &CubeClParameterGenerationId,
        batch_identity: &str,
    ) -> Result<Self, CubeClGraphForwardError> {
        if !is_valid_execution_identifier(batch_identity) {
            return Err(CubeClGraphForwardError::InvalidBatchIdentity);
        }
        Ok(Self {
            parameter_generation_id: copy_text(parameter_generation_id.as_str())?,
            batch_identity: copy_text(batch_identity)?,
            invocation_identities: Vec::new(),
        })
    }

    pub(super) fn record(
        &mut self,
        invocation_identity: &str,
    ) -> Result<(), CubeClGraphForwardError> {
        if !is_valid_execution_identifier(invocation_identity)
            || self
                .invocation_identities
                .iter()
                .any(|retained| retained == invocation_identity)
        {
            return Err(CubeClGraphForwardError::InvalidInvocationIdentity);
        }
        let identity = copy_text(invocation_identity)?;
        self.invocation_identities
            .try_reserve(1)
            .map_err(|_| CubeClGraphForwardError::AllocationFailed)?;
        self.invocation_identities.push(identity);
        Ok(())
    }

    pub(super) fn finish(self) -> CubeClActivationCache {
        let remaining_record_count = self.invocation_identities.len();
        CubeClActivationCache {
            parameter_generation_id: self.parameter_generation_id,
            batch_identity: self.batch_identity,
            invocation_identities: self.invocation_identities.into_boxed_slice(),
            remaining_record_count,
        }
    }
}

pub(super) fn copy_text(value: &str) -> Result<String, CubeClGraphForwardError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_| CubeClGraphForwardError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
