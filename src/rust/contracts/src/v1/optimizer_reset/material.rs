//! Immutable reset-material DTOs and exact payload authentication.

use kamerton_cryptography::{sha256_hex, sha256_hex_eq_constant_time};

use super::{OptimizerResetRepresentationError, OptimizerResetSelection};

/// Fixed tensor axis for one row or column reset slice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerResetTensorAxis {
    /// One fixed row.
    Row,
    /// One fixed column.
    Column,
}

/// One owned ephemeral little-endian binary32 reset slice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerResetTensorMaterial {
    parameter_name: String,
    axis: OptimizerResetTensorAxis,
    fixed_index: u64,
    extent: u64,
    payload: Vec<u8>,
    payload_sha256: String,
}

impl OptimizerResetTensorMaterial {
    /// Captures one provider-owned payload before optimizer authentication.
    #[must_use]
    pub fn new(
        parameter_name: String,
        axis: OptimizerResetTensorAxis,
        fixed_index: u64,
        extent: u64,
        payload: Vec<u8>,
        payload_sha256: String,
    ) -> Self {
        Self {
            parameter_name,
            axis,
            fixed_index,
            extent,
            payload,
            payload_sha256,
        }
    }
}

/// Expected state and law identities authenticated by a reset-material provider.
#[derive(Clone, Copy, Debug)]
pub struct OptimizerResetMaterialAuthority<'authority> {
    /// Canonical admitted-configuration payload identity.
    pub configuration_sha256: &'authority str,
    /// Current authenticated parameter-generation identity.
    pub current_parameter_generation_id: &'authority str,
    /// Exact numeric parameter seed whose fixed-width hexadecimal identity must match.
    pub parameter_seed: u64,
    /// Canonical initialization-event lineage identity.
    pub initialization_lineage_identity_sha256: &'authority str,
    /// Explicit neuron-reset PRNG law identity.
    pub neuron_reset_prng_id: &'authority str,
}

/// Exact optimizer-derived material request passed to the provider.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerResetMaterialRequest {
    configuration_identity: String,
    configuration_sha256: String,
    current_parameter_generation_id: String,
    parameter_seed_identity: String,
    initialization_lineage_identity_sha256: String,
    selections: Vec<OptimizerResetSelection>,
    neuron_reset_prng_id: String,
}

impl OptimizerResetMaterialRequest {
    /// Captures one complete engine-authenticated request for an external material provider.
    #[must_use]
    pub fn new(
        authorities: super::OptimizerResetAuthorityValues<'_>,
        selections: Vec<OptimizerResetSelection>,
    ) -> Self {
        Self {
            configuration_identity: authorities.configuration_identity.to_owned(),
            configuration_sha256: authorities.configuration_sha256.to_owned(),
            current_parameter_generation_id: authorities.current_parameter_generation_id.to_owned(),
            parameter_seed_identity: authorities.parameter_seed_identity.to_owned(),
            initialization_lineage_identity_sha256: authorities
                .initialization_event_identity_sha256
                .to_owned(),
            selections,
            neuron_reset_prng_id: authorities.neuron_reset_prng_id.to_owned(),
        }
    }

    /// Returns the frozen configuration identity.
    #[must_use]
    pub fn configuration_identity(&self) -> &str {
        &self.configuration_identity
    }

    /// Returns the authenticated configuration SHA-256.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the current parameter-generation identity.
    #[must_use]
    pub fn current_parameter_generation_id(&self) -> &str {
        &self.current_parameter_generation_id
    }

    /// Returns the exact configured parameter-seed identity.
    #[must_use]
    pub fn parameter_seed_identity(&self) -> &str {
        &self.parameter_seed_identity
    }

    /// Returns the initialization lineage identity.
    #[must_use]
    pub fn initialization_lineage_identity_sha256(&self) -> &str {
        &self.initialization_lineage_identity_sha256
    }

    /// Returns the complete canonical optimizer-derived selections.
    #[must_use]
    pub fn selections(&self) -> &[OptimizerResetSelection] {
        &self.selections
    }

    /// Returns the explicit neuron reset law identity.
    #[must_use]
    pub fn neuron_reset_prng_id(&self) -> &str {
        &self.neuron_reset_prng_id
    }

    /// Returns whether this request matches the provider's authenticated state and PRNG law.
    #[must_use]
    pub fn matches_provider_authority(
        &self,
        expected: OptimizerResetMaterialAuthority<'_>,
    ) -> bool {
        self.configuration_identity == super::OPTIMIZER_RESET_CONFIGURATION_IDENTITY
            && self.configuration_sha256 == expected.configuration_sha256
            && self.current_parameter_generation_id == expected.current_parameter_generation_id
            && self.parameter_seed_identity == format!("0x{:016x}", expected.parameter_seed)
            && self.initialization_lineage_identity_sha256
                == expected.initialization_lineage_identity_sha256
            && self.neuron_reset_prng_id == expected.neuron_reset_prng_id
    }
}

/// One provider result slice bound to one optimizer-derived selection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerResetSliceMaterial {
    selection: OptimizerResetSelection,
    up_projection_row: OptimizerResetTensorMaterial,
    gate_projection_row: OptimizerResetTensorMaterial,
    down_projection_column: OptimizerResetTensorMaterial,
}

impl OptimizerResetSliceMaterial {
    /// Captures all three provider tensor materials.
    #[must_use]
    pub const fn new(
        selection: OptimizerResetSelection,
        up_projection_row: OptimizerResetTensorMaterial,
        gate_projection_row: OptimizerResetTensorMaterial,
        down_projection_column: OptimizerResetTensorMaterial,
    ) -> Self {
        Self {
            selection,
            up_projection_row,
            gate_projection_row,
            down_projection_column,
        }
    }

    /// Separates the echoed selection and its three owned material payloads.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        OptimizerResetSelection,
        OptimizerResetTensorMaterial,
        OptimizerResetTensorMaterial,
        OptimizerResetTensorMaterial,
    ) {
        (
            self.selection,
            self.up_projection_row,
            self.gate_projection_row,
            self.down_projection_column,
        )
    }
}

/// Authenticates and decodes one exact little-endian binary32 material payload.
///
/// # Errors
///
/// Returns a typed binding, finite-value, extent, or allocation refusal.
pub fn decode_optimizer_reset_tensor_material(
    material: OptimizerResetTensorMaterial,
    expected_parameter_name: &str,
    expected_axis: OptimizerResetTensorAxis,
    expected_fixed_index: u64,
    expected_extent: u64,
) -> Result<Vec<f32>, OptimizerResetRepresentationError> {
    let expected_bytes = expected_extent
        .checked_mul(4)
        .ok_or(OptimizerResetRepresentationError::ExtentUnrepresentable)?;
    if material.parameter_name != expected_parameter_name
        || material.axis != expected_axis
        || material.fixed_index != expected_fixed_index
        || material.extent != expected_extent
        || u64::try_from(material.payload.len())
            .map_err(|_error| OptimizerResetRepresentationError::ExtentUnrepresentable)?
            != expected_bytes
        || !sha256_hex_eq_constant_time(&sha256_hex(&material.payload), &material.payload_sha256)
    {
        return Err(OptimizerResetRepresentationError::InvalidMaterial(
            "tensor binding",
        ));
    }
    let length = usize::try_from(expected_extent)
        .map_err(|_error| OptimizerResetRepresentationError::ExtentUnrepresentable)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_error| OptimizerResetRepresentationError::AllocationFailed)?;
    for bytes in material.payload.as_chunks::<4>().0 {
        let value = f32::from_bits(u32::from_le_bytes(*bytes));
        if !value.is_finite() {
            return Err(OptimizerResetRepresentationError::InvalidMaterial(
                "nonfinite tensor value",
            ));
        }
        values.push(value);
    }
    Ok(values)
}
