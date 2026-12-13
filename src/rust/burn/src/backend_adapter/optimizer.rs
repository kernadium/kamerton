//! Burn device allocation adapter for optimizer-owned state.

use burn::tensor::{Bool, DType, Int, Tensor, Transaction};

use crate::engine::{BurnResidentGradientSource, RankedTensor};
use crate::optimizer::{
    OptimizerAgeTransitionReceipt, OptimizerAgeTransitionRequest,
    OptimizerBinary32TransitionReceipt, OptimizerBinary32TransitionRequest,
    OptimizerQ8TransitionReceipt, OptimizerQ8TransitionRequest, OptimizerStateAllocationAuthority,
    OptimizerStateAllocationError, OptimizerStateAllocationPort, OptimizerStateInitialValue,
    OptimizerStateLoadPort, OptimizerStateTensorDescriptor, OptimizerStepDevicePort,
    OptimizerStepError, device_program,
};

use super::BurnOptimizerContext;

mod allocation;
mod gradient_source;
mod program_cache;
mod reset;
mod status_receipt;
mod step_finite_gate;
use allocation::{allocate_tensor, copy_allocation_text, upload_tensor};
pub(crate) use program_cache::BurnOptimizerProgramCache;
pub(crate) use reset::BurnOptimizerResetPort;
pub(crate) use status_receipt::authenticate_step_completion_boundary;
#[cfg(test)]
pub(crate) use status_receipt::read_device_status;

type BurnStepResult<Value> = Result<Value, OptimizerStepError>;
pub(crate) struct BurnStepStatus {
    valid: Tensor<1, Bool>,
    finite: Tensor<1, Bool>,
}
type BurnAgeReceipt = OptimizerAgeTransitionReceipt<BurnOptimizerAllocation, BurnStepStatus>;
type BurnBinaryReceipt =
    OptimizerBinary32TransitionReceipt<BurnOptimizerAllocation, BurnStepStatus>;
type BurnQ8Receipt = OptimizerQ8TransitionReceipt<BurnOptimizerAllocation, BurnStepStatus>;
macro_rules! allocation_accessor {
    ($method:ident, $variant:ident, $tensor:ty) => {
        fn $method(&self) -> BurnStepResult<$tensor> {
            match &self.tensor {
                BurnOptimizerTensor::$variant(tensor) => Ok(tensor.clone()),
                _ => Err(OptimizerStepError::InventoryMismatch),
            }
        }
    };
}

macro_rules! allocation_constructor {
    ($function:ident, $variant:ident, $tensor:ty) => {
        fn $function(tensor: $tensor) -> BurnOptimizerAllocation {
            BurnOptimizerAllocation {
                tensor: BurnOptimizerTensor::$variant(tensor),
            }
        }
    };
}

macro_rules! resident_inputs {
    ($method:ident, $parameter_method:ident, $gradient_variant:ident, $dimension:literal) => {
        fn $method(
            &self,
            index: usize,
        ) -> BurnStepResult<(Tensor<$dimension>, Tensor<$dimension>)> {
            let parameter = self
                .context
                .engine
                .parameter_registry()
                .entries()
                .get(index)
                .and_then(|entry| entry.$parameter_method())
                .ok_or(OptimizerStepError::InventoryMismatch)?;
            let gradient = match self.gradients.resident_tensor(index) {
                Some(RankedTensor::$gradient_variant(tensor)) => tensor,
                _ => return Err(OptimizerStepError::InventoryMismatch),
            };
            if parameter.dtype() != DType::F32
                || gradient.dtype() != DType::F32
                || parameter.dims() != gradient.dims()
            {
                return Err(OptimizerStepError::InventoryMismatch);
            }
            // The training graph owns autodiff wrappers, while optimizer arithmetic is a
            // terminal consumer over the same resident allocations. Remove both operands from
            // the tape before combining them with optimizer-owned state on Burn's inner ROCm
            // backend.
            Ok((
                parameter.clone().without_autodiff(),
                gradient.clone().without_autodiff().mask_fill(
                    self.input_finite
                        .clone()
                        .bool_not()
                        .reshape([1; $dimension])
                        .expand(gradient.dims()),
                    0.0,
                ),
            ))
        }
    };
}

macro_rules! binary_receipt {
    ($function:ident, $dimension:literal, $constructor:ident) => {
        fn $function(
            observed: device_program::Binary32Transition<$dimension>,
        ) -> BurnBinaryReceipt {
            OptimizerBinary32TransitionReceipt {
                parameter: $constructor(observed.parameter),
                first_moment: $constructor(observed.first_moment),
                second_moment: $constructor(observed.second_moment),
                status: BurnStepStatus {
                    valid: observed.status,
                    finite: observed.finite,
                },
            }
        }
    };
}

macro_rules! binary_step_method {
    ($method:ident, $inputs:ident, $program:ident, $allocation:ident, $receipt:ident) => {
        fn $method(
            &self,
            request: OptimizerBinary32TransitionRequest<'_, Self::Allocation>,
        ) -> BurnStepResult<BurnBinaryReceipt> {
            let (parameter, gradient) = self.$inputs(request.parameter_index)?;
            let observed = device_program::$program(
                device_program::Binary32ProgramInput {
                    parameter,
                    gradient,
                    current_first: request.current_first.$allocation()?,
                    current_second: request.current_second.$allocation()?,
                    next_first_products: request.next_first_products.binary32_rank_one()?,
                    next_second_products: request.next_second_products.binary32_rank_one()?,
                    active_cohorts: active_cohorts(self.context, request.active_cohorts),
                },
                request.cohort,
                request.scalars,
                request.decayable,
            );
            Ok($receipt(observed))
        }
    };
}

fn active_cohorts(context: &BurnOptimizerContext<'_>, mask: Option<&[u8]>) -> Option<Tensor<1>> {
    mask.map(|values| {
        #[cfg(test)]
        crate::transfer_observation::host_upload();
        let data = burn::tensor::TensorData::new(
            values.iter().copied().map(f32::from).collect::<Vec<_>>(),
            [values.len()],
        );
        Tensor::from_data(data, (&context.engine.device().clone().inner(), DType::F32))
    })
}

#[derive(Debug)]
enum BurnOptimizerTensor {
    Binary32RankOne(Tensor<1>),
    Binary32RankTwo(Tensor<2>),
    Unsigned8RankTwo(Tensor<2, Int>),
    Unsigned64Scalar(Tensor<1, Int>),
}
/// Opaque Burn-owned resident allocation retained by optimizer state or a private candidate.
#[derive(Debug)]
pub struct BurnOptimizerAllocation {
    tensor: BurnOptimizerTensor,
}

impl OptimizerStateAllocationPort for BurnOptimizerContext<'_> {
    type Allocation = BurnOptimizerAllocation;

    fn authority(
        &self,
    ) -> Result<OptimizerStateAllocationAuthority, OptimizerStateAllocationError> {
        Ok(OptimizerStateAllocationAuthority::new(
            copy_allocation_text(self.engine.configuration_sha256())?,
            copy_allocation_text(self.engine.parameter_generation_id().as_str())?,
        ))
    }

    fn allocate(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        initial_value: OptimizerStateInitialValue,
    ) -> Result<Self::Allocation, OptimizerStateAllocationError> {
        if descriptor.data_type() != initial_value.data_type() {
            return Err(OptimizerStateAllocationError::UnsupportedDescriptor);
        }
        let optimizer_device = self.engine.device().clone().inner();
        let tensor = allocate_tensor(
            &optimizer_device,
            descriptor.shape(),
            descriptor.data_type(),
            initial_value,
        )?;
        Ok(BurnOptimizerAllocation { tensor })
    }

    fn synchronize(&self) -> Result<(), OptimizerStateAllocationError> {
        self.engine
            .device()
            .sync()
            .map_err(|error| OptimizerStateAllocationError::Runtime {
                operation: "synchronize fresh state",
                detail: format!("{error:?}"),
            })
    }
}

impl OptimizerStateLoadPort for BurnOptimizerContext<'_> {
    fn upload(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        payload: &[u8],
    ) -> Result<Self::Allocation, OptimizerStateAllocationError> {
        let optimizer_device = self.engine.device().clone().inner();
        let tensor = upload_tensor(
            &optimizer_device,
            descriptor.shape(),
            descriptor.data_type(),
            payload,
        )?;
        Ok(BurnOptimizerAllocation { tensor })
    }
}

pub(crate) struct BurnOptimizerStepPort<'input, GradientSource: ?Sized> {
    pub(crate) context: &'input BurnOptimizerContext<'input>,
    pub(crate) gradients: &'input GradientSource,
    input_finite: Tensor<1, Bool>,
}

impl<GradientSource> OptimizerStepDevicePort for BurnOptimizerStepPort<'_, GradientSource>
where
    GradientSource: BurnResidentGradientSource + ?Sized,
{
    type Allocation = BurnOptimizerAllocation;
    type Status = BurnStepStatus;

    fn authority(&self) -> Result<OptimizerStateAllocationAuthority, OptimizerStepError> {
        Ok(OptimizerStateAllocationPort::authority(self.context)?)
    }

    fn advance_ages(
        &self,
        request: OptimizerAgeTransitionRequest<'_, Self::Allocation>,
    ) -> BurnStepResult<BurnAgeReceipt> {
        let observed = device_program::advance_ages_selected(
            request.current_first.binary32_rank_one()?,
            request.current_second.binary32_rank_one()?,
            request.current_count.unsigned64_scalar()?,
            request.expected_count,
            request.scalars,
            active_cohorts(self.context, request.active_cohorts),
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

    binary_step_method!(
        apply_binary32_rank_one,
        rank_one_inputs,
        apply_binary32_rank_one,
        binary32_rank_one,
        binary32_receipt_rank_one
    );
    binary_step_method!(
        apply_binary32_rank_two,
        rank_two_inputs,
        apply_binary32_rank_two,
        binary32_rank_two,
        binary32_receipt_rank_two
    );

    fn apply_q8_rank_two(
        &self,
        request: OptimizerQ8TransitionRequest<'_, Self::Allocation>,
    ) -> BurnStepResult<BurnQ8Receipt> {
        let (parameter, gradient) = self.rank_two_inputs(request.parameter_index)?;
        let device = self.context.engine.device().clone().inner();
        let (signed_codebook, unsigned_codebook) = self.context.program_cache.codebooks(
            &device,
            request.signed_codebook,
            request.unsigned_codebook,
        );
        let observed = device_program::apply_q8_rank_two(
            device_program::Q8ProgramInput {
                parameter,
                gradient,
                moments: device_program::Q8CurrentMoments {
                    first_code: request.current_first_code.unsigned8_rank_two()?,
                    first_scale: request.current_first_scale.binary32_rank_one()?,
                    second_code: request.current_second_code.unsigned8_rank_two()?,
                    second_scale: request.current_second_scale.binary32_rank_one()?,
                    signed_codebook,
                    unsigned_codebook,
                },
                next_first_products: request.next_first_products.binary32_rank_one()?,
                next_second_products: request.next_second_products.binary32_rank_one()?,
                active_cohorts: active_cohorts(self.context, request.active_cohorts),
            },
            request.cohort,
            request.scalars,
            request.decayable,
        );
        Ok(OptimizerQ8TransitionReceipt {
            parameter: binary32_rank_two(observed.parameter),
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

    fn complete(
        &self,
        statuses: Box<[Self::Status]>,
        update_count: &Self::Allocation,
        expected_count: u64,
    ) -> Result<(), OptimizerStepError> {
        let status_count = statuses.len();
        let mut transaction = Transaction::default();
        for status in statuses {
            transaction = transaction.register(status.valid).register(status.finite);
        }
        let transaction = transaction.register(update_count.unsigned64_scalar()?);
        let boundary = self
            .context
            .engine
            .complete_transaction(transaction)
            .map_err(|error| runtime_error("completion", error))?;
        authenticate_step_completion_boundary(boundary, status_count, expected_count)
    }

    fn aggregate_status(&self, statuses: &[Self::Status]) -> Self::Status {
        self.whole_status(statuses)
    }

    fn gate_parameter(
        &self,
        index: usize,
        next: &mut Self::Allocation,
        status: &Self::Status,
    ) -> BurnStepResult<()> {
        self.retain_parameter(index, next, status)
    }

    fn gate_state(
        &self,
        next: &mut Self::Allocation,
        current: &Self::Allocation,
        status: &Self::Status,
    ) -> BurnStepResult<()> {
        self.retain_allocation(next, current, status)
    }
}

impl BurnOptimizerAllocation {
    allocation_accessor!(binary32_rank_one, Binary32RankOne, Tensor<1>);
    allocation_accessor!(binary32_rank_two, Binary32RankTwo, Tensor<2>);
    allocation_accessor!(unsigned8_rank_two, Unsigned8RankTwo, Tensor<2, Int>);
    allocation_accessor!(unsigned64_scalar, Unsigned64Scalar, Tensor<1, Int>);

    pub(crate) fn register_readback(&self, transaction: Transaction) -> Transaction {
        match &self.tensor {
            BurnOptimizerTensor::Binary32RankOne(tensor) => {
                transaction.register(tensor.clone().without_autodiff())
            }
            BurnOptimizerTensor::Binary32RankTwo(tensor) => {
                transaction.register(tensor.clone().without_autodiff())
            }
            BurnOptimizerTensor::Unsigned8RankTwo(tensor) => transaction.register(tensor.clone()),
            BurnOptimizerTensor::Unsigned64Scalar(tensor) => transaction.register(tensor.clone()),
        }
    }

    pub(crate) fn into_parameter_tensor(self) -> Result<RankedTensor, OptimizerStepError> {
        match self.tensor {
            BurnOptimizerTensor::Binary32RankOne(tensor) => Ok(RankedTensor::RankOne(tensor)),
            BurnOptimizerTensor::Binary32RankTwo(tensor) => Ok(RankedTensor::RankTwo(tensor)),
            BurnOptimizerTensor::Unsigned8RankTwo(_) | BurnOptimizerTensor::Unsigned64Scalar(_) => {
                Err(OptimizerStepError::InventoryMismatch)
            }
        }
    }
}

impl<GradientSource> BurnOptimizerStepPort<'_, GradientSource>
where
    GradientSource: BurnResidentGradientSource + ?Sized,
{
    resident_inputs!(rank_one_inputs, rank_one_tensor, RankOne, 1);
    resident_inputs!(rank_two_inputs, rank_two_tensor, RankTwo, 2);
}

allocation_constructor!(binary32_rank_one, Binary32RankOne, Tensor<1>);
allocation_constructor!(binary32_rank_two, Binary32RankTwo, Tensor<2>);
allocation_constructor!(unsigned8_rank_two, Unsigned8RankTwo, Tensor<2, Int>);
allocation_constructor!(unsigned64_scalar, Unsigned64Scalar, Tensor<1, Int>);
binary_receipt!(binary32_receipt_rank_one, 1, binary32_rank_one);
binary_receipt!(binary32_receipt_rank_two, 2, binary32_rank_two);

fn runtime_error(
    operation: &'static str,
    error: burn::tensor::ExecutionError,
) -> OptimizerStepError {
    OptimizerStepError::Runtime {
        operation,
        detail: format!("{error:?}"),
    }
}

#[cfg(all(test, feature = "rocm"))]
mod when_optimizer_state_is_allocated_tests;
#[cfg(all(test, feature = "rocm"))]
pub(crate) mod when_optimizer_step_is_applied_tests;

#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub(crate) mod when_nonfinite_step_is_gated_tests;
