//! Composition adapter from existing engine weight materialization to the optimizer-owned port.

use crate::configuration::{AdmittedConfiguration, InitializationRecord, ParameterShapePlan};
use kamerton_configuration::{ResetMaterialAuthorityError, authenticate_reset_material_request};
use kamerton_cryptography::sha256_hex;
use kamerton_host_optimizer::{
    OptimizerResetError, OptimizerResetMaterialProvider, OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult, OptimizerResetSliceMaterial, OptimizerResetTensorAxis,
    OptimizerResetTensorMaterial, RESET_MATERIAL_PROVIDER_IDENTITY, RESET_MATERIAL_ROUTE_IDENTITY,
};

/// Binds reset material to authenticated configuration, lineage, and current generation.
pub struct ResetMaterialProvider<'source> {
    /// Immutable admitted destination configuration.
    pub configuration: &'source AdmittedConfiguration,
    /// Authenticated ordinary source initialization lineage.
    pub initialization: &'source InitializationRecord,
    /// Current authenticated parameter generation.
    pub generation: &'source str,
}

impl OptimizerResetMaterialProvider for ResetMaterialProvider<'_> {
    fn materialize(
        &self,
        request: &OptimizerResetMaterialRequest,
    ) -> Result<OptimizerResetMaterialResult, OptimizerResetError> {
        self.authenticate(request)?;
        let plan = ParameterShapePlan::new(self.configuration.model_configuration());
        let mut slices = Vec::new();
        slices
            .try_reserve_exact(request.selections().len())
            .map_err(|_| OptimizerResetError::AllocationFailed)?;
        for selection in request.selections() {
            let coordinate = selection.coordinate();
            let block = coordinate.block_number();
            let index = coordinate.intermediate_index();
            let weights = kamerton_host_parameters::materialize_neuron_reset_weights(
                plan.model_configuration(),
                self.initialization.parameter_seed(),
                block,
                index,
                selection.neuron_reset_generation(),
            )
            .map_err(material_error)?;
            let matrix = block
                .checked_mul(3)
                .and_then(|value| value.checked_add(1))
                .ok_or(OptimizerResetError::ExtentUnrepresentable)?;
            slices.push(OptimizerResetSliceMaterial::new(
                selection.clone(),
                tensor(&plan, matrix, index, false, weights.up_row())?,
                tensor(&plan, matrix + 1, index, false, weights.gate_row())?,
                tensor(&plan, matrix + 2, index, true, weights.down_column())?,
            ));
        }
        Ok(OptimizerResetMaterialResult::new(
            request.clone(),
            RESET_MATERIAL_PROVIDER_IDENTITY.to_owned(),
            request.parameter_seed_identity().to_owned(),
            RESET_MATERIAL_ROUTE_IDENTITY.to_owned(),
            request.initialization_lineage_identity_sha256().to_owned(),
            slices,
        ))
    }
}

impl ResetMaterialProvider<'_> {
    fn authenticate(
        &self,
        request: &OptimizerResetMaterialRequest,
    ) -> Result<(), OptimizerResetError> {
        authenticate_reset_material_request(
            self.configuration,
            self.initialization,
            self.generation,
            request,
        )
        .map_err(|error| match error {
            ResetMaterialAuthorityError::InitializationIdentity => {
                OptimizerResetError::InvalidAuthority("initialization identity")
            }
            ResetMaterialAuthorityError::PrngIdentity(reason) => {
                OptimizerResetError::InvalidAuthority(reason)
            }
            ResetMaterialAuthorityError::AuthorityMismatch => {
                OptimizerResetError::InvalidAuthority("native reset material request")
            }
        })
    }
}

fn tensor(
    plan: &ParameterShapePlan,
    matrix: u64,
    index: u64,
    column: bool,
    values: &[f32],
) -> Result<OptimizerResetTensorMaterial, OptimizerResetError> {
    let descriptor = plan.matrix_descriptor(matrix)?;
    let payload =
        kamerton_tensorpack::encode_binary32_payload(values).map_err(|error| match error {
            kamerton_tensorpack::Binary32PayloadEncodeError::ByteCountOverflow => {
                OptimizerResetError::ExtentUnrepresentable
            }
            kamerton_tensorpack::Binary32PayloadEncodeError::AllocationFailed => {
                OptimizerResetError::AllocationFailed
            }
        })?;
    let digest = sha256_hex(&payload);
    Ok(OptimizerResetTensorMaterial::new(
        descriptor.canonical_name().to_owned(),
        if column {
            OptimizerResetTensorAxis::Column
        } else {
            OptimizerResetTensorAxis::Row
        },
        index,
        values.len() as u64,
        payload,
        digest,
    ))
}

fn material_error(
    error: kamerton_host_parameters::ParameterInitializationError,
) -> OptimizerResetError {
    match error {
        kamerton_host_parameters::ParameterInitializationError::NonFiniteValue => {
            OptimizerResetError::InvalidMaterial("nonfinite tensor value")
        }
        kamerton_host_parameters::ParameterInitializationError::AllocationFailed => {
            OptimizerResetError::AllocationFailed
        }
        _ => OptimizerResetError::MaterialProvider,
    }
}
