//! rust_burn reset primitive execution and bounded completion over consumer-owned raw ports.

use super::status_receipt::authenticate_reset_completion_boundary;
use super::{
    BurnOptimizerAllocation, BurnOptimizerContext, BurnStepStatus, binary32_rank_one,
    unsigned64_scalar,
};
use crate::engine::{BurnParameterRegistry, RankedTensor};
use crate::optimizer::reset_device_port::{
    OptimizerResetDevicePort, ResetAgeRequest, ResetBinaryReceipt, ResetBinaryRequest,
    ResetQ8Receipt, ResetQ8Request,
};
use crate::optimizer::{
    OptimizerAgeTransitionReceipt, OptimizerResetError, OptimizerStepError, ResetParameterMaterial,
    device_program,
};
use burn::tensor::{DType, Int, Tensor, TensorData, Transaction};
use kamerton_configuration::ParameterShapeDescriptor;

mod parameter;

pub(crate) struct BurnOptimizerResetPort<'context, 'engine> {
    pub(crate) context: &'context BurnOptimizerContext<'engine>,
}

impl OptimizerResetDevicePort for BurnOptimizerResetPort<'_, '_> {
    type Allocation = BurnOptimizerAllocation;
    type Parameter = RankedTensor;
    type Registry = BurnParameterRegistry;
    type Status = BurnStepStatus;
    type Selection = Tensor<1, Int>;
    type Material = parameter::UploadedMaterial;
    type Codebooks = (Tensor<1>, Tensor<1>);

    fn require_parameter(&self, index: usize) -> Result<(), OptimizerResetError> {
        self.context
            .engine
            .parameter_registry()
            .entries()
            .get(index)
            .ok_or_else(parameter::inventory_mismatch)?;
        Ok(())
    }

    fn upload_selection(&self, selected: Vec<u8>) -> Result<Self::Selection, OptimizerResetError> {
        let length = selected.len();
        if length == 0 {
            return Err(OptimizerResetError::InvalidSelection);
        }
        let device = self.context.engine.device().clone().inner();
        #[cfg(test)]
        crate::transfer_observation::host_upload();
        Ok(Tensor::from_data(
            TensorData::new(selected, [length]),
            (&device, DType::U8),
        ))
    }

    fn reset_ages(
        &self,
        request: ResetAgeRequest<'_, Self::Allocation>,
        selected: Self::Selection,
    ) -> Result<OptimizerAgeTransitionReceipt<Self::Allocation, Self::Status>, OptimizerResetError>
    {
        let observed = device_program::reset_ages(
            device_program::ResetAgeInput {
                current_first: request.first.binary32_rank_one()?,
                current_second: request.second.binary32_rank_one()?,
                current_count: request.count.unsigned64_scalar()?,
                selected_cohorts: selected,
            },
            request.expected_count,
        );
        Ok(OptimizerAgeTransitionReceipt {
            first_beta_product: binary32_rank_one(observed.first_beta_product),
            second_beta_product: binary32_rank_one(observed.second_beta_product),
            update_count: unsigned64_scalar(observed.update_count),
            status: BurnStepStatus {
                valid: observed.status,
                finite: observed.finite,
            },
        })
    }

    fn codebooks(
        &self,
        signed: &[f32; 256],
        unsigned: &[f32; 256],
    ) -> Result<Self::Codebooks, OptimizerResetError> {
        let device = self.context.engine.device().clone().inner();
        Ok(self
            .context
            .program_cache
            .codebooks(&device, signed, unsigned))
    }

    fn upload_material(
        &self,
        dimensions: &[u64],
        material: ResetParameterMaterial,
    ) -> Result<Self::Material, OptimizerResetError> {
        parameter::upload_material(self.context, dimensions, material)
    }

    fn reset_binary32(
        &self,
        request: ResetBinaryRequest<'_, Self::Allocation>,
        material: Self::Material,
    ) -> Result<
        ResetBinaryReceipt<Self::Allocation, Self::Parameter, Self::Status>,
        OptimizerResetError,
    > {
        parameter::reset_binary32(self.context, request, material)
    }

    fn reset_q8(
        &self,
        request: ResetQ8Request<'_, Self::Allocation>,
        material: Self::Material,
        codebooks: &Self::Codebooks,
    ) -> Result<ResetQ8Receipt<Self::Allocation, Self::Parameter, Self::Status>, OptimizerResetError>
    {
        parameter::reset_q8(self.context, request, material, codebooks)
    }

    fn complete(
        &self,
        age_status: Self::Status,
        parameter_statuses: Vec<Self::Status>,
        update_count: &Self::Allocation,
        expected_count: u64,
        parameters: Box<[(ParameterShapeDescriptor, Self::Parameter)]>,
        generation: String,
    ) -> Result<Self::Registry, OptimizerResetError> {
        complete_candidate(
            age_status,
            parameter_statuses,
            update_count,
            expected_count,
            parameters,
            generation,
        )
    }

    fn generation<'registry>(&self, registry: &'registry Self::Registry) -> &'registry str {
        registry.generation_id().as_str()
    }
}

fn complete_candidate(
    age_status: BurnStepStatus,
    parameter_statuses: Vec<BurnStepStatus>,
    update_count: &BurnOptimizerAllocation,
    expected_count: u64,
    parameters: Box<[(ParameterShapeDescriptor, RankedTensor)]>,
    generation: String,
) -> Result<BurnParameterRegistry, OptimizerResetError> {
    let status_count = parameter_statuses
        .len()
        .checked_add(1)
        .ok_or(OptimizerResetError::ExtentUnrepresentable)?;
    let mut transaction = Transaction::default()
        .register(age_status.valid)
        .register(age_status.finite);
    for status in parameter_statuses {
        transaction = transaction.register(status.valid).register(status.finite);
    }
    transaction = update_count.register_readback(transaction);
    for (_descriptor, tensor) in &parameters {
        transaction = tensor.register(transaction);
    }
    let mut boundary = transaction.try_execute().map_err(|error| {
        OptimizerResetError::Transition(OptimizerStepError::Runtime {
            operation: "optimizer reset completion",
            detail: format!("{error:?}"),
        })
    })?;
    let receipt_count = status_count
        .checked_mul(2)
        .and_then(|count| count.checked_add(1))
        .ok_or(OptimizerResetError::ExtentUnrepresentable)?;
    if boundary.len() < receipt_count {
        return Err(OptimizerResetError::Transition(
            OptimizerStepError::InvalidDeviceReceipt("tensor count"),
        ));
    }
    let parameter_readback = boundary.split_off(receipt_count);
    authenticate_reset_completion_boundary(boundary, status_count, expected_count)?;
    let registry =
        BurnParameterRegistry::from_resident_readback(parameters, parameter_readback, generation)
            .map_err(|error| {
            OptimizerResetError::Transition(match error {
                crate::engine::BurnResidentParameterRegistryError::NonFinite => {
                    OptimizerStepError::NonFiniteStepValue
                }
                crate::engine::BurnResidentParameterRegistryError::Invalid => {
                    OptimizerStepError::InventoryMismatch
                }
            })
        })?;
    Ok(registry)
}
