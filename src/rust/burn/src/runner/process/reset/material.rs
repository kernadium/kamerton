//! rust_burn-owned cohort traversal and authenticated production reset material.

use crate::optimizer::{
    OptimizerResetMaterialProvider, OptimizerResetMaterialProviderError as Failure,
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis, OptimizerResetTensorMaterial,
};
use kamerton_configuration::{
    AdmittedConfiguration, InitializationRecord, ParameterShapePlan,
    authenticate_reset_material_request,
};
use kamerton_cryptography::sha256_hex;
use kamerton_determinism::{StrictNormalMath, indexed_neuron_reset_normal, neuron_reset_address};

#[cfg(test)]
#[path = "material/tests.rs"]
mod when_reset_material_is_provided_tests;

pub(super) struct MaterialProvider<'a> {
    pub(super) configuration: &'a AdmittedConfiguration,
    pub(super) initialization: &'a InitializationRecord,
    pub(super) generation: &'a str,
}

impl OptimizerResetMaterialProvider for MaterialProvider<'_> {
    fn materialize(
        &self,
        request: &OptimizerResetMaterialRequest,
    ) -> Result<OptimizerResetMaterialResult, Failure> {
        self.authenticate(request)?;
        let model = self.configuration.model_configuration();
        let plan = ParameterShapePlan::new(model);
        let mut slices = Vec::new();
        slices
            .try_reserve_exact(request.selections().len())
            .map_err(|_| Failure::Refused)?;
        for selection in request.selections() {
            let coordinate = selection.coordinate();
            if coordinate.block_number() >= model.block_count() as u64
                || coordinate.intermediate_index() >= model.intermediate_width() as u64
            {
                return Err(Failure::Refused);
            }
            let first = coordinate
                .block_number()
                .checked_mul(3)
                .and_then(|value| value.checked_add(1))
                .ok_or(Failure::Refused)?;
            let index = coordinate.intermediate_index();
            let generation = selection.neuron_reset_generation();
            slices.push(OptimizerResetSliceMaterial::new(
                selection.clone(),
                self.tensor(
                    &plan,
                    (first, index),
                    generation,
                    OptimizerResetTensorAxis::Row,
                )?,
                self.tensor(
                    &plan,
                    (first + 1, index),
                    generation,
                    OptimizerResetTensorAxis::Row,
                )?,
                self.tensor(
                    &plan,
                    (first + 2, index),
                    generation,
                    OptimizerResetTensorAxis::Column,
                )?,
            ));
        }
        Ok(OptimizerResetMaterialResult::new(
            request.clone(),
            "kamerton:reset-material-provider:1.0".into(),
            request.parameter_seed_identity().into(),
            "kamerton:prng:neuron-reset-weight-slices:1".into(),
            request.initialization_lineage_identity_sha256().into(),
            slices,
        ))
    }
}

impl MaterialProvider<'_> {
    fn authenticate(&self, request: &OptimizerResetMaterialRequest) -> Result<(), Failure> {
        authenticate_reset_material_request(
            self.configuration,
            self.initialization,
            self.generation,
            request,
        )
        .map_err(|_| Failure::Refused)
    }

    fn tensor(
        &self,
        plan: &ParameterShapePlan,
        (ordinal, index): (u64, u64),
        generation: u32,
        axis: OptimizerResetTensorAxis,
    ) -> Result<OptimizerResetTensorMaterial, Failure> {
        let descriptor = plan
            .matrix_descriptor(ordinal)
            .map_err(|_| Failure::Refused)?;
        let [rows, columns] = descriptor.shape().dimensions() else {
            return Err(Failure::Refused);
        };
        let length = match axis {
            OptimizerResetTensorAxis::Row => *columns,
            OptimizerResetTensorAxis::Column => *rows,
        };
        let last = rows
            .checked_mul(*columns)
            .and_then(|value| value.checked_sub(1))
            .ok_or(Failure::Refused)?;
        neuron_reset_address(ordinal, generation, last, 255).map_err(|_| Failure::Refused)?;
        let scale = crate::engine::effective_scale(
            self.configuration.model_configuration(),
            descriptor.graph_role(),
        )
        .map_err(|_| Failure::Refused)?;
        let mut math = StrictNormalMath::admit().map_err(|_| Failure::Refused)?;
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(
                usize::try_from(length)
                    .map_err(|_| Failure::Refused)?
                    .checked_mul(4)
                    .ok_or(Failure::Refused)?,
            )
            .map_err(|_| Failure::Refused)?;
        for offset in 0..length {
            let element = match axis {
                OptimizerResetTensorAxis::Row => index * columns + offset,
                OptimizerResetTensorAxis::Column => offset * columns + index,
            };
            let normal = indexed_neuron_reset_normal(
                self.initialization.parameter_seed(),
                ordinal,
                generation,
                element,
                &mut math,
            )
            .map_err(|_| Failure::Refused)?;
            let value = crate::engine::multiply32(normal, scale);
            if !value.is_finite() {
                return Err(Failure::NonFiniteValue);
            }
            payload.extend(value.to_le_bytes());
        }
        let digest = sha256_hex(&payload);
        Ok(OptimizerResetTensorMaterial::new(
            descriptor.canonical_name().into(),
            axis,
            index,
            length,
            payload,
            digest,
        ))
    }
}
