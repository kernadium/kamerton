//! Concrete resident AdamW/q8/reset operations over optimizer-selected raw buffers.

use kamerton_contracts::v1::{ElementDataType, TensorShape};

use super::device_bindings::{
    AgeTensors, BinaryMomentTensors, CodebookTensors, ParameterTensors, Q8MomentTensors,
    ResetAgeTensors, ResetBinaryMomentTensors, ResetParameterTensors, ResetQ8MomentTensors,
};
use super::transition_scalars::StepScalars;
use super::{OptimizerResetError, OptimizerStepError};

pub(crate) trait ResidentOptimizerPort {
    type Buffer;
    type Allocation;

    fn buffer<'input>(&self, allocation: &'input Self::Allocation) -> &'input Self::Buffer;
    fn own_buffer(&self, buffer: Self::Buffer) -> Self::Allocation;
    fn require_buffer(
        &self,
        buffer: &Self::Buffer,
        shape: &TensorShape,
        dtype: ElementDataType,
    ) -> Result<(), OptimizerStepError>;
    fn allocate(
        &self,
        shape: &TensorShape,
        dtype: ElementDataType,
    ) -> Result<Self::Buffer, OptimizerStepError>;
    fn upload_unsigned8(&self, values: &[u8]) -> Result<Self::Buffer, OptimizerStepError>;
    fn upload_binary32(&self, values: &[f32]) -> Result<Self::Buffer, OptimizerStepError>;
    fn read_binary32(
        &self,
        buffer: &Self::Buffer,
        shape: &TensorShape,
    ) -> Result<Vec<f32>, OptimizerStepError>;
    fn advance_ages(
        &self,
        tensors: AgeTensors<'_, Self::Buffer>,
        scalars: &StepScalars,
    ) -> Result<(), OptimizerStepError>;
    fn apply_binary32(
        &self,
        parameter: ParameterTensors<'_, Self::Buffer>,
        moments: BinaryMomentTensors<'_, Self::Buffer>,
        scalars: &StepScalars,
        apply_decay: u32,
    ) -> Result<(), OptimizerStepError>;
    fn apply_q8(
        &self,
        parameter: ParameterTensors<'_, Self::Buffer>,
        moments: Q8MomentTensors<'_, Self::Buffer>,
        codebooks: &CodebookTensors<Self::Buffer>,
        scalars: &StepScalars,
        apply_decay: u32,
    ) -> Result<(), OptimizerStepError>;
    fn reset_ages(
        &self,
        tensors: ResetAgeTensors<'_, Self::Buffer>,
    ) -> Result<(), OptimizerResetError>;
    fn reset_binary32(
        &self,
        parameter: ResetParameterTensors<'_, Self::Buffer>,
        moments: ResetBinaryMomentTensors<'_, Self::Buffer>,
    ) -> Result<(), OptimizerResetError>;
    fn reset_q8(
        &self,
        parameter: ResetParameterTensors<'_, Self::Buffer>,
        moments: ResetQ8MomentTensors<'_, Self::Buffer>,
        codebooks: &CodebookTensors<Self::Buffer>,
    ) -> Result<(), OptimizerResetError>;
    fn finish_step(&self) -> Result<(), OptimizerStepError>;
    fn finish_reset(&self) -> Result<(), OptimizerResetError>;
}
