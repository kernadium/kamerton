//! Test-only injected raw-operation refusals around the actual selected CubeCL client.

use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use std::cell::Cell;

use crate::backend_adapter::{CubeClOptimizerAllocation, CubeClResidentOptimizerPort};
use crate::optimizer::device_bindings::{
    AgeTensors, BinaryMomentTensors, CodebookTensors, ParameterTensors, Q8MomentTensors,
    ResetAgeTensors, ResetBinaryMomentTensors, ResetParameterTensors, ResetQ8MomentTensors,
};
use crate::optimizer::resident_device_port::ResidentOptimizerPort;
use crate::optimizer::transition_scalars::StepScalars;
use crate::optimizer::{OptimizerResetError, OptimizerStepError};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FailureKind {
    Allocation,
    Upload,
    Launch,
    NonfiniteStatus,
    Completion,
}

pub(super) struct FailureControlPort<'client> {
    inner: CubeClResidentOptimizerPort<'client>,
    kind: FailureKind,
    fail_on: usize,
    matches: Cell<usize>,
    allocations: Cell<usize>,
    completions: Cell<usize>,
}

impl<'client> FailureControlPort<'client> {
    pub(super) fn new(
        inner: CubeClResidentOptimizerPort<'client>,
        kind: FailureKind,
        fail_on: usize,
    ) -> Self {
        Self {
            inner,
            kind,
            fail_on,
            matches: Cell::new(0),
            allocations: Cell::new(0),
            completions: Cell::new(0),
        }
    }

    pub(super) fn successful_allocations(&self) -> usize {
        self.allocations.get()
    }
    pub(super) fn successful_operations(&self) -> usize {
        self.completions.get()
    }
    pub(super) fn reached_failure(&self) -> bool {
        self.matches.get() == self.fail_on
    }

    fn refuse(&self, kind: FailureKind) -> Result<(), OptimizerStepError> {
        if kind != self.kind {
            return Ok(());
        }
        let observed = self.matches.get() + 1;
        self.matches.set(observed);
        if observed != self.fail_on {
            return Ok(());
        }
        Err(match kind {
            FailureKind::Allocation => OptimizerStepError::AllocationFailed,
            FailureKind::NonfiniteStatus => {
                OptimizerStepError::NonFinite("injected resident device status")
            }
            FailureKind::Upload => Self::runtime_refusal("injected resident upload"),
            FailureKind::Launch => Self::runtime_refusal("injected resident launch"),
            FailureKind::Completion => Self::runtime_refusal("injected resident completion"),
        })
    }

    fn runtime_refusal(operation: &'static str) -> OptimizerStepError {
        OptimizerStepError::Runtime {
            operation,
            detail: "OPTIMIZER_DEVICE_EARLY_ADOPTION control".to_owned(),
        }
    }

    fn completed(&self, result: Result<(), OptimizerStepError>) -> Result<(), OptimizerStepError> {
        result?;
        self.completions.set(self.completions.get() + 1);
        self.refuse(FailureKind::NonfiniteStatus)?;
        self.refuse(FailureKind::Completion)
    }

    fn reset_completed(
        &self,
        result: Result<(), OptimizerResetError>,
    ) -> Result<(), OptimizerResetError> {
        result?;
        self.completed(Ok(()))?;
        Ok(())
    }
}

impl ResidentOptimizerPort for FailureControlPort<'_> {
    type Buffer = TensorHandle;
    type Allocation = CubeClOptimizerAllocation;

    fn buffer<'input>(&self, allocation: &'input Self::Allocation) -> &'input Self::Buffer {
        self.inner.buffer(allocation)
    }
    fn own_buffer(&self, buffer: Self::Buffer) -> Self::Allocation {
        self.inner.own_buffer(buffer)
    }
    fn require_buffer(
        &self,
        buffer: &Self::Buffer,
        shape: &TensorShape,
        dtype: ElementDataType,
    ) -> Result<(), OptimizerStepError> {
        self.inner.require_buffer(buffer, shape, dtype)
    }

    fn allocate(
        &self,
        shape: &TensorShape,
        dtype: ElementDataType,
    ) -> Result<Self::Buffer, OptimizerStepError> {
        self.refuse(FailureKind::Allocation)?;
        let buffer = self.inner.allocate(shape, dtype)?;
        self.allocations.set(self.allocations.get() + 1);
        Ok(buffer)
    }

    fn upload_unsigned8(&self, values: &[u8]) -> Result<Self::Buffer, OptimizerStepError> {
        self.refuse(FailureKind::Upload)?;
        self.inner.upload_unsigned8(values)
    }

    fn upload_binary32(&self, values: &[f32]) -> Result<Self::Buffer, OptimizerStepError> {
        self.refuse(FailureKind::Upload)?;
        self.inner.upload_binary32(values)
    }

    fn read_binary32(
        &self,
        buffer: &Self::Buffer,
        shape: &TensorShape,
    ) -> Result<Vec<f32>, OptimizerStepError> {
        self.inner.read_binary32(buffer, shape)
    }

    fn advance_ages(
        &self,
        tensors: AgeTensors<'_, Self::Buffer>,
        scalars: &StepScalars,
    ) -> Result<(), OptimizerStepError> {
        self.refuse(FailureKind::Launch)?;
        self.completed(self.inner.advance_ages(tensors, scalars))
    }

    fn apply_binary32(
        &self,
        parameter: ParameterTensors<'_, Self::Buffer>,
        moments: BinaryMomentTensors<'_, Self::Buffer>,
        scalars: &StepScalars,
        decay: u32,
    ) -> Result<(), OptimizerStepError> {
        self.refuse(FailureKind::Launch)?;
        self.completed(
            self.inner
                .apply_binary32(parameter, moments, scalars, decay),
        )
    }

    fn apply_q8(
        &self,
        parameter: ParameterTensors<'_, Self::Buffer>,
        moments: Q8MomentTensors<'_, Self::Buffer>,
        codebooks: &CodebookTensors<Self::Buffer>,
        scalars: &StepScalars,
        decay: u32,
    ) -> Result<(), OptimizerStepError> {
        self.refuse(FailureKind::Launch)?;
        self.completed(
            self.inner
                .apply_q8(parameter, moments, codebooks, scalars, decay),
        )
    }

    fn reset_ages(
        &self,
        tensors: ResetAgeTensors<'_, Self::Buffer>,
    ) -> Result<(), OptimizerResetError> {
        self.refuse(FailureKind::Launch)?;
        self.reset_completed(self.inner.reset_ages(tensors))
    }

    fn reset_binary32(
        &self,
        parameter: ResetParameterTensors<'_, Self::Buffer>,
        moments: ResetBinaryMomentTensors<'_, Self::Buffer>,
    ) -> Result<(), OptimizerResetError> {
        self.refuse(FailureKind::Launch)?;
        self.reset_completed(self.inner.reset_binary32(parameter, moments))
    }

    fn reset_q8(
        &self,
        parameter: ResetParameterTensors<'_, Self::Buffer>,
        moments: ResetQ8MomentTensors<'_, Self::Buffer>,
        codebooks: &CodebookTensors<Self::Buffer>,
    ) -> Result<(), OptimizerResetError> {
        self.refuse(FailureKind::Launch)?;
        self.reset_completed(self.inner.reset_q8(parameter, moments, codebooks))
    }

    fn finish_step(&self) -> Result<(), OptimizerStepError> {
        self.inner.finish_step()
    }

    fn finish_reset(&self) -> Result<(), OptimizerResetError> {
        self.inner.finish_reset()
    }
}
