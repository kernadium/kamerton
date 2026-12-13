//! Selected-client implementation of concrete optimizer-selected raw-buffer operations.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::{ElementDataType, TensorShape};

use super::CubeClOptimizerAllocation;
use super::phase_status::StatusBatch;
use super::reset_launch;
use super::step_launch;
use super::step_storage::{empty_tensor, require_tensor};
use crate::engine::{InitializedCubeClEngine, completion::CubeClCompletionSlot};
use crate::optimizer::device_bindings::{
    AgeTensors, BinaryMomentTensors, CodebookTensors, ParameterTensors, Q8MomentTensors,
    ResetAgeTensors, ResetBinaryMomentTensors, ResetParameterTensors, ResetQ8MomentTensors,
};
use crate::optimizer::resident_device_port::ResidentOptimizerPort;
use crate::optimizer::transition_scalars::StepScalars;
use crate::optimizer::{OptimizerResetError, OptimizerStepError};

pub(crate) struct CubeClResidentOptimizerPort<'client> {
    client: &'client Client,
    completion: CubeClCompletionSlot,
    status_batch: StatusBatch,
}

impl<'client> CubeClResidentOptimizerPort<'client> {
    pub(crate) fn new(engine: &'client InitializedCubeClEngine) -> Self {
        Self {
            client: engine.client(),
            completion: engine.completion().clone(),
            status_batch: StatusBatch::default(),
        }
    }
}

impl ResidentOptimizerPort for CubeClResidentOptimizerPort<'_> {
    type Buffer = TensorHandle;
    type Allocation = CubeClOptimizerAllocation;

    fn buffer<'input>(&self, allocation: &'input Self::Allocation) -> &'input Self::Buffer {
        allocation.tensor()
    }

    fn own_buffer(&self, buffer: Self::Buffer) -> Self::Allocation {
        CubeClOptimizerAllocation::new(buffer)
    }

    fn require_buffer(
        &self,
        buffer: &Self::Buffer,
        shape: &TensorShape,
        dtype: ElementDataType,
    ) -> Result<(), OptimizerStepError> {
        require_tensor(buffer, shape, dtype)
    }

    fn allocate(
        &self,
        shape: &TensorShape,
        dtype: ElementDataType,
    ) -> Result<Self::Buffer, OptimizerStepError> {
        empty_tensor(self.client, shape, dtype)
    }

    fn upload_unsigned8(&self, values: &[u8]) -> Result<Self::Buffer, OptimizerStepError> {
        Ok(step_launch::upload_unsigned8(self.client, values))
    }

    fn upload_binary32(&self, values: &[f32]) -> Result<Self::Buffer, OptimizerStepError> {
        Ok(step_launch::upload_binary32(self.client, values))
    }

    fn read_binary32(
        &self,
        buffer: &Self::Buffer,
        shape: &TensorShape,
    ) -> Result<Vec<f32>, OptimizerStepError> {
        #[cfg(test)]
        crate::transfer_observation::parameter();
        let bytes = self
            .client
            .read_one(buffer.handle.clone())
            .map_err(|error| OptimizerStepError::Runtime {
                operation: "candidate parameter readback",
                detail: error.to_string(),
            })?;
        let expected = usize::try_from(shape.element_count())
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?
            .checked_mul(size_of::<f32>())
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        if bytes.len() != expected {
            return Err(OptimizerStepError::ReadbackByteCountMismatch {
                role: "candidate parameter",
                expected,
                actual: bytes.len(),
            });
        }
        let values = f32::from_bytes(&bytes).to_vec();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(OptimizerStepError::NonFinite("candidate parameter"));
        }
        Ok(values)
    }

    fn advance_ages(
        &self,
        tensors: AgeTensors<'_, Self::Buffer>,
        scalars: &StepScalars,
    ) -> Result<(), OptimizerStepError> {
        step_launch::advance_ages(self.client, &self.status_batch, tensors, scalars)
    }

    fn apply_binary32(
        &self,
        parameter: ParameterTensors<'_, Self::Buffer>,
        moments: BinaryMomentTensors<'_, Self::Buffer>,
        scalars: &StepScalars,
        apply_decay: u32,
    ) -> Result<(), OptimizerStepError> {
        step_launch::apply_binary32(
            self.client,
            &self.status_batch,
            parameter,
            moments,
            scalars,
            apply_decay,
            "binary32 AdamW transition",
        )
    }

    fn apply_q8(
        &self,
        parameter: ParameterTensors<'_, Self::Buffer>,
        moments: Q8MomentTensors<'_, Self::Buffer>,
        codebooks: &CodebookTensors<Self::Buffer>,
        scalars: &StepScalars,
        apply_decay: u32,
    ) -> Result<(), OptimizerStepError> {
        step_launch::apply_q8(
            self.client,
            &self.status_batch,
            parameter,
            moments,
            codebooks,
            scalars,
            apply_decay,
        )
    }

    fn reset_ages(
        &self,
        tensors: ResetAgeTensors<'_, Self::Buffer>,
    ) -> Result<(), OptimizerResetError> {
        reset_launch::reset_ages(self.client, &self.status_batch, tensors)
    }

    fn reset_binary32(
        &self,
        parameter: ResetParameterTensors<'_, Self::Buffer>,
        moments: ResetBinaryMomentTensors<'_, Self::Buffer>,
    ) -> Result<(), OptimizerResetError> {
        reset_launch::reset_binary32(self.client, &self.status_batch, parameter, moments)
    }

    fn reset_q8(
        &self,
        parameter: ResetParameterTensors<'_, Self::Buffer>,
        moments: ResetQ8MomentTensors<'_, Self::Buffer>,
        codebooks: &CodebookTensors<Self::Buffer>,
    ) -> Result<(), OptimizerResetError> {
        reset_launch::reset_q8(
            self.client,
            &self.status_batch,
            parameter,
            moments,
            codebooks,
        )
    }

    fn finish_step(&self) -> Result<(), OptimizerStepError> {
        self.status_batch
            .finish_with_completion(self.client, &self.completion)
    }

    fn finish_reset(&self) -> Result<(), OptimizerResetError> {
        self.status_batch
            .finish_with_completion(self.client, &self.completion)?;
        Ok(())
    }
}
