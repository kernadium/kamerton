//! Complete reset-event values, slice hashing, and exact canonical v1 encoding.

use kamerton_cryptography::{Sha256, is_lowercase_sha256_hex};

use crate::v1::is_valid_execution_identifier;

use super::{OptimizerResetRepresentationError, OptimizerResetSelection};

const SLICE_DOMAIN: &[u8] = b"kamerton.neuron-reset-slice/v1\0";

/// One selected coordinate bound to its exact material digests.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerResetEventSlice {
    pub(super) selection: OptimizerResetSelection,
    pub(super) up_projection_row_sha256: String,
    pub(super) gate_projection_row_sha256: String,
    pub(super) down_projection_column_sha256: String,
}

impl OptimizerResetEventSlice {
    /// Captures an engine-authenticated selection and its three material identities.
    #[must_use]
    pub fn new(
        selection: OptimizerResetSelection,
        up_projection_row_sha256: String,
        gate_projection_row_sha256: String,
        down_projection_column_sha256: String,
    ) -> Self {
        Self {
            selection,
            up_projection_row_sha256,
            gate_projection_row_sha256,
            down_projection_column_sha256,
        }
    }

    /// Returns the optimizer-derived selection.
    #[must_use]
    pub const fn selection(&self) -> &OptimizerResetSelection {
        &self.selection
    }

    /// Returns the up-projection row digest.
    #[must_use]
    pub fn up_projection_row_sha256(&self) -> &str {
        &self.up_projection_row_sha256
    }

    /// Returns the gate-projection row digest.
    #[must_use]
    pub fn gate_projection_row_sha256(&self) -> &str {
        &self.gate_projection_row_sha256
    }

    /// Returns the down-projection column digest.
    #[must_use]
    pub fn down_projection_column_sha256(&self) -> &str {
        &self.down_projection_column_sha256
    }
}

/// Borrowed scalar values used to build one immutable reset event.
#[derive(Clone, Copy, Debug)]
pub struct OptimizerResetEventValues<'identity> {
    /// Explicit reset-action identity.
    pub action_identity_sha256: &'identity str,
    /// Initialization event anchoring continuity.
    pub initialization_event_identity_sha256: &'identity str,
    /// Optional external reset-policy identity.
    pub policy_identity_sha256: Option<&'identity str>,
    /// Exact fixed-width hexadecimal parameter seed.
    pub parameter_seed: &'identity str,
    /// Closed configuration identifier for the optimizer variant.
    pub optimizer_variant_identifier: &'identity str,
    /// Parameter generation before reset.
    pub pre_parameter_generation_id: &'identity str,
    /// Parameter generation after reset.
    pub post_parameter_generation_id: &'identity str,
    /// Reset-continuity ledger identity before reset.
    pub pre_generation_ledger_sha256: &'identity str,
    /// Reset-continuity ledger identity after reset.
    pub post_generation_ledger_sha256: &'identity str,
}

/// Complete immutable backend-free evidence for one optimizer reset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerResetEvent {
    pub(super) action_identity_sha256: String,
    pub(super) initialization_event_identity_sha256: String,
    pub(super) policy_identity_sha256: Option<String>,
    pub(super) parameter_seed: String,
    pub(super) optimizer_variant_identifier: String,
    pub(super) selected_slices: Vec<OptimizerResetEventSlice>,
    pub(super) pre_parameter_generation_id: String,
    pub(super) post_parameter_generation_id: String,
    pub(super) pre_generation_ledger_sha256: String,
    pub(super) post_generation_ledger_sha256: String,
}

impl OptimizerResetEvent {
    /// Validates and captures one complete event representation.
    ///
    /// # Errors
    ///
    /// Returns an authority refusal for a malformed identity, seed, or empty variant identifier.
    pub fn new(
        values: OptimizerResetEventValues<'_>,
        selected_slices: Vec<OptimizerResetEventSlice>,
    ) -> Result<Self, OptimizerResetRepresentationError> {
        validate_event_values(&values, &selected_slices)?;
        Ok(Self {
            action_identity_sha256: values.action_identity_sha256.to_owned(),
            initialization_event_identity_sha256: values
                .initialization_event_identity_sha256
                .to_owned(),
            policy_identity_sha256: values.policy_identity_sha256.map(str::to_owned),
            parameter_seed: values.parameter_seed.to_owned(),
            optimizer_variant_identifier: values.optimizer_variant_identifier.to_owned(),
            selected_slices,
            pre_parameter_generation_id: values.pre_parameter_generation_id.to_owned(),
            post_parameter_generation_id: values.post_parameter_generation_id.to_owned(),
            pre_generation_ledger_sha256: values.pre_generation_ledger_sha256.to_owned(),
            post_generation_ledger_sha256: values.post_generation_ledger_sha256.to_owned(),
        })
    }

    /// Returns the explicit action identity.
    #[must_use]
    pub fn action_identity_sha256(&self) -> &str {
        &self.action_identity_sha256
    }

    /// Returns the initialization lineage identity.
    #[must_use]
    pub fn initialization_event_identity_sha256(&self) -> &str {
        &self.initialization_event_identity_sha256
    }

    /// Returns the optional policy identity.
    #[must_use]
    pub fn policy_identity_sha256(&self) -> Option<&str> {
        self.policy_identity_sha256.as_deref()
    }

    /// Returns the frozen hexadecimal parameter seed.
    #[must_use]
    pub fn parameter_seed(&self) -> &str {
        &self.parameter_seed
    }

    /// Returns the engine-authenticated optimizer-variant identifier.
    #[must_use]
    pub fn optimizer_variant_identifier(&self) -> &str {
        &self.optimizer_variant_identifier
    }

    /// Returns canonical block-major selected slices.
    #[must_use]
    pub fn selected_slices(&self) -> &[OptimizerResetEventSlice] {
        &self.selected_slices
    }

    /// Returns the pre-reset parameter generation.
    #[must_use]
    pub fn pre_parameter_generation_id(&self) -> &str {
        &self.pre_parameter_generation_id
    }

    /// Returns the post-reset parameter generation.
    #[must_use]
    pub fn post_parameter_generation_id(&self) -> &str {
        &self.post_parameter_generation_id
    }

    /// Returns the pre-reset ledger identity.
    #[must_use]
    pub fn pre_generation_ledger_sha256(&self) -> &str {
        &self.pre_generation_ledger_sha256
    }

    /// Returns the post-reset ledger identity.
    #[must_use]
    pub fn post_generation_ledger_sha256(&self) -> &str {
        &self.post_generation_ledger_sha256
    }
}

/// Hashes one exact binary32 reset slice under the frozen parameter-name-and-extent domain.
#[must_use]
pub fn optimizer_reset_slice_sha256(parameter_name: &str, values: &[f32]) -> String {
    let mut digest = Sha256::new();
    digest.update(SLICE_DOMAIN);
    digest.update(parameter_name.as_bytes());
    digest.update(b"\0fp32\0");
    digest.update(values.len().to_string().as_bytes());
    digest.update(&[0]);
    for value in values {
        digest.update(&value.to_bits().to_le_bytes());
    }
    digest.finalize_hex()
}

fn validate_event_values(
    values: &OptimizerResetEventValues<'_>,
    slices: &[OptimizerResetEventSlice],
) -> Result<(), OptimizerResetRepresentationError> {
    let identities = [
        values.action_identity_sha256,
        values.initialization_event_identity_sha256,
        values.pre_parameter_generation_id,
        values.post_parameter_generation_id,
        values.pre_generation_ledger_sha256,
        values.post_generation_ledger_sha256,
    ];
    let invalid_slice = slices.iter().any(|slice| {
        !is_lowercase_sha256_hex(&slice.up_projection_row_sha256)
            || !is_lowercase_sha256_hex(&slice.gate_projection_row_sha256)
            || !is_lowercase_sha256_hex(&slice.down_projection_column_sha256)
    });
    if identities
        .iter()
        .any(|identity| !is_lowercase_sha256_hex(identity))
        || values
            .policy_identity_sha256
            .is_some_and(|identity| !is_lowercase_sha256_hex(identity))
        || !valid_parameter_seed(values.parameter_seed)
        || !is_valid_execution_identifier(values.optimizer_variant_identifier)
        || slices.is_empty()
        || invalid_slice
    {
        return Err(OptimizerResetRepresentationError::InvalidAuthority("event"));
    }
    Ok(())
}

fn valid_parameter_seed(value: &str) -> bool {
    value.len() == 18
        && value.starts_with("0x")
        && value.as_bytes()[2..]
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}
