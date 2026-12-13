//! The production reset-material provider: PRNG-001 explicit-neuron-reset slices for exactly
//! one authenticated reset request of one training state.
//!
//! The provider refuses a request that names another configuration, parameter generation, seed,
//! initialization lineage or PRNG-001 identity than the state it serves, and echoes the request
//! with the unchanged provider and route identities.

use kamerton_configuration::{
    AdmittedConfiguration, InitializationRecord, ParameterShapePlan,
    authenticate_reset_material_request,
};
use kamerton_cryptography::sha256_hex;

use crate::engine::materialize_neuron_reset_weights;
use crate::optimizer::{
    OptimizerResetMaterialProvider, OptimizerResetMaterialProviderError,
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis, OptimizerResetTensorMaterial, RESET_MATERIAL_PROVIDER_IDENTITY,
    RESET_MATERIAL_ROUTE_IDENTITY,
};

/// Materializes reset slices for one training state's configuration, lineage and generation.
pub struct CubeClResetMaterialProvider<'a> {
    configuration: &'a AdmittedConfiguration,
    initialization: &'a InitializationRecord,
    generation: &'a str,
}

impl<'a> CubeClResetMaterialProvider<'a> {
    /// Binds the provider to the state whose current generation is `generation`.
    #[must_use]
    pub const fn new(
        configuration: &'a AdmittedConfiguration,
        initialization: &'a InitializationRecord,
        generation: &'a str,
    ) -> Self {
        Self {
            configuration,
            initialization,
            generation,
        }
    }

    fn authenticate(
        &self,
        request: &OptimizerResetMaterialRequest,
    ) -> Result<(), OptimizerResetMaterialProviderError> {
        authenticate_reset_material_request(
            self.configuration,
            self.initialization,
            self.generation,
            request,
        )
        .map_err(|_| OptimizerResetMaterialProviderError)
    }
}

impl OptimizerResetMaterialProvider for CubeClResetMaterialProvider<'_> {
    fn materialize(
        &self,
        request: &OptimizerResetMaterialRequest,
    ) -> Result<OptimizerResetMaterialResult, OptimizerResetMaterialProviderError> {
        self.authenticate(request)?;
        let model = self.configuration.model_configuration();
        let plan = ParameterShapePlan::new(model);
        let mut slices = Vec::new();
        slices
            .try_reserve_exact(request.selections().len())
            .map_err(|_| OptimizerResetMaterialProviderError)?;
        for selection in request.selections() {
            let coordinate = selection.coordinate();
            let index = coordinate.intermediate_index();
            let weights = materialize_neuron_reset_weights(
                model,
                self.initialization.parameter_seed(),
                (coordinate.block_number(), index),
                selection.neuron_reset_generation(),
            )
            .map_err(|_| OptimizerResetMaterialProviderError)?;
            let up = coordinate
                .block_number()
                .checked_mul(3)
                .and_then(|value| value.checked_add(1))
                .ok_or(OptimizerResetMaterialProviderError)?;
            slices.push(OptimizerResetSliceMaterial::new(
                selection.clone(),
                tensor(
                    &plan,
                    (up, index),
                    OptimizerResetTensorAxis::Row,
                    weights.up_row(),
                )?,
                tensor(
                    &plan,
                    (up + 1, index),
                    OptimizerResetTensorAxis::Row,
                    weights.gate_row(),
                )?,
                tensor(
                    &plan,
                    (up + 2, index),
                    OptimizerResetTensorAxis::Column,
                    weights.down_column(),
                )?,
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

fn tensor(
    plan: &ParameterShapePlan,
    (matrix, index): (u64, u64),
    axis: OptimizerResetTensorAxis,
    values: &[f32],
) -> Result<OptimizerResetTensorMaterial, OptimizerResetMaterialProviderError> {
    let descriptor = plan
        .matrix_descriptor(matrix)
        .map_err(|_| OptimizerResetMaterialProviderError)?;
    let payload = kamerton_tensorpack::encode_binary32_payload(values)
        .map_err(|_| OptimizerResetMaterialProviderError)?;
    let digest = sha256_hex(&payload);
    Ok(OptimizerResetTensorMaterial::new(
        descriptor.canonical_name().to_owned(),
        axis,
        index,
        u64::try_from(values.len()).map_err(|_| OptimizerResetMaterialProviderError)?,
        payload,
        digest,
    ))
}
