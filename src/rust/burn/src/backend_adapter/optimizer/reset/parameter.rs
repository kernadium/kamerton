//! Raw rust_burn reset uploads and fixed program invocation; representation decisions remain host-owned.

use super::super::{
    BurnOptimizerAllocation, BurnOptimizerContext, BurnStepStatus, binary32_rank_one,
    binary32_rank_two, unsigned8_rank_two,
};
use crate::engine::RankedTensor;
use crate::optimizer::reset_device_port::{
    ResetBinaryReceipt, ResetBinaryRequest, ResetQ8Receipt, ResetQ8Request,
};
use crate::optimizer::{OptimizerResetError, OptimizerStepError, device_program};
use burn::tensor::{DType, Int, Tensor, TensorData};

pub(crate) enum UploadedMaterial {
    RankOne(Tensor<1, Int>, Tensor<1>),
    RankTwo(Tensor<2, Int>, Tensor<2>),
}

type BinaryReceipt = ResetBinaryReceipt<BurnOptimizerAllocation, RankedTensor, BurnStepStatus>;
type Q8Receipt = ResetQ8Receipt<BurnOptimizerAllocation, RankedTensor, BurnStepStatus>;

pub(super) fn reset_binary32(
    context: &BurnOptimizerContext<'_>,
    request: ResetBinaryRequest<'_, BurnOptimizerAllocation>,
    material: UploadedMaterial,
) -> Result<BinaryReceipt, OptimizerResetError> {
    let parameter = context
        .engine
        .parameter_registry()
        .entries()
        .get(request.parameter_index)
        .ok_or_else(inventory_mismatch)?;
    match material {
        UploadedMaterial::RankOne(mask, values) => {
            transition_binary32_rank_one(parameter, request.first, request.second, mask, values)
        }
        UploadedMaterial::RankTwo(mask, values) => {
            transition_binary32_rank_two(parameter, request.first, request.second, mask, values)
        }
    }
}

macro_rules! transition_binary32 {
    ($function:ident, $dimension:literal, $parameter:ident, $allocation:ident, $ranked:ident) => {
        fn $function(
            current_parameter: &crate::engine::BurnParameterRegistryEntry,
            first: &BurnOptimizerAllocation,
            second: &BurnOptimizerAllocation,
            mask: Tensor<$dimension, Int>,
            values: Tensor<$dimension>,
        ) -> Result<BinaryReceipt, OptimizerResetError> {
            let observed = device_program::reset_binary32(device_program::ResetBinary32Input {
                parameter: current_parameter
                    .$parameter()
                    .ok_or_else(inventory_mismatch)?
                    .clone()
                    .without_autodiff(),
                current_first: first.$allocation()?,
                current_second: second.$allocation()?,
                replacement_mask: mask,
                replacement_values: values,
            });
            Ok(ResetBinaryReceipt {
                parameter: RankedTensor::$ranked(observed.parameter),
                first: $allocation(observed.first_moment),
                second: $allocation(observed.second_moment),
                status: BurnStepStatus {
                    valid: observed.status,
                    finite: observed.finite,
                },
            })
        }
    };
}

transition_binary32!(
    transition_binary32_rank_one,
    1,
    rank_one_tensor,
    binary32_rank_one,
    RankOne
);
transition_binary32!(
    transition_binary32_rank_two,
    2,
    rank_two_tensor,
    binary32_rank_two,
    RankTwo
);

pub(super) fn reset_q8(
    context: &BurnOptimizerContext<'_>,
    request: ResetQ8Request<'_, BurnOptimizerAllocation>,
    material: UploadedMaterial,
    codebooks: &(Tensor<1>, Tensor<1>),
) -> Result<Q8Receipt, OptimizerResetError> {
    let UploadedMaterial::RankTwo(mask, values) = material else {
        return Err(inventory_mismatch());
    };
    let current_parameter = context
        .engine
        .parameter_registry()
        .entries()
        .get(request.parameter_index)
        .ok_or_else(inventory_mismatch)?;
    let observed = device_program::reset_q8(device_program::ResetQ8Input {
        parameter: current_parameter
            .rank_two_tensor()
            .ok_or_else(inventory_mismatch)?
            .clone()
            .without_autodiff(),
        moments: device_program::Q8CurrentMoments {
            first_code: request.first_code.unsigned8_rank_two()?,
            first_scale: request.first_scale.binary32_rank_one()?,
            second_code: request.second_code.unsigned8_rank_two()?,
            second_scale: request.second_scale.binary32_rank_one()?,
            signed_codebook: codebooks.0.clone(),
            unsigned_codebook: codebooks.1.clone(),
        },
        replacement_mask: mask,
        replacement_values: values,
    });
    Ok(ResetQ8Receipt {
        parameter: RankedTensor::RankTwo(observed.parameter),
        first_code: unsigned8_rank_two(observed.first_code),
        first_scale: binary32_rank_one(observed.first_scale),
        second_code: unsigned8_rank_two(observed.second_code),
        second_scale: binary32_rank_one(observed.second_scale),
        status: BurnStepStatus {
            valid: observed.status,
            finite: observed.finite,
        },
    })
}

pub(super) fn upload_material(
    context: &BurnOptimizerContext<'_>,
    dimensions: &[u64],
    material: crate::optimizer::ResetParameterMaterial,
) -> Result<UploadedMaterial, OptimizerResetError> {
    let device = context.engine.device().clone().inner();
    let crate::optimizer::ResetParameterMaterial { mask, values } = material;
    match dimensions {
        [length] => {
            let length = usize::try_from(*length)
                .map_err(|_error| OptimizerResetError::ExtentUnrepresentable)?;
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            let mask_tensor =
                Tensor::from_data(TensorData::new(mask, [length]), (&device, DType::U8));
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            let value_tensor =
                Tensor::from_data(TensorData::new(values, [length]), (&device, DType::F32));
            Ok(UploadedMaterial::RankOne(mask_tensor, value_tensor))
        }
        [rows, columns] => {
            let dimensions = [
                usize::try_from(*rows)
                    .map_err(|_error| OptimizerResetError::ExtentUnrepresentable)?,
                usize::try_from(*columns)
                    .map_err(|_error| OptimizerResetError::ExtentUnrepresentable)?,
            ];
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            let mask_tensor =
                Tensor::from_data(TensorData::new(mask, dimensions), (&device, DType::U8));
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            let value_tensor =
                Tensor::from_data(TensorData::new(values, dimensions), (&device, DType::F32));
            Ok(UploadedMaterial::RankTwo(mask_tensor, value_tensor))
        }
        _ => Err(inventory_mismatch()),
    }
}

pub(super) fn inventory_mismatch() -> OptimizerResetError {
    OptimizerResetError::Transition(OptimizerStepError::InventoryMismatch)
}
