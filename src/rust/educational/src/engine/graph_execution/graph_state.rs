//! Engine-private compute parameters and exact forward activation ownership.

use crate::configuration::WorkloadConfiguration;
use std::sync::{Arc, Weak};

use crate::data_type::{BFloat16, Tensor, TensorView};
use crate::kernels::{
    DenseForwardResult, EducationalExecutionProfile, KernelStorage, MatrixMultiplicationResult,
    OperatorError, RmsNormForwardResult,
};

use super::super::ParameterRegistry;

#[cfg(test)]
thread_local! {
    static PARAMETER_PREPARATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in crate::engine) fn parameter_preparation_count() -> u64 {
    PARAMETER_PREPARATIONS.with(std::cell::Cell::get)
}

#[derive(Debug)]
pub(in crate::engine) struct ComputeParameterEntry<Element: KernelStorage> {
    canonical_name: String,
    tensor: Tensor<Element>,
}

#[derive(Debug)]
pub(in crate::engine) struct ComputeParameterRegistry<Element: KernelStorage> {
    entries: Box<[ComputeParameterEntry<Element>]>,
}

impl<Element: KernelStorage> ComputeParameterRegistry<Element> {
    pub(in crate::engine) fn materialize(
        parameters: &ParameterRegistry,
    ) -> Result<Self, OperatorError> {
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(parameters.len())
            .map_err(|_| OperatorError::ExtentOverflow)?;
        for parameter in parameters.entries() {
            let mut values = Vec::new();
            values
                .try_reserve_exact(parameter.values().len())
                .map_err(|_| OperatorError::ExtentOverflow)?;
            for value in parameter.values() {
                values.push(Element::store(*value).map_err(|_| OperatorError::NonFiniteValue)?);
            }
            let tensor = Tensor::new(values, parameter.shape().clone())
                .map_err(|_| OperatorError::ExtentOverflow)?;
            entries.push(ComputeParameterEntry {
                canonical_name: parameter.canonical_name().to_owned(),
                tensor,
            });
        }
        #[cfg(test)]
        PARAMETER_PREPARATIONS.with(|value| value.set(value.get() + 1));
        Ok(Self {
            entries: entries.into_boxed_slice(),
        })
    }

    pub(in crate::engine) fn get(
        &self,
        canonical_name: &str,
    ) -> Result<&Tensor<Element>, OperatorError> {
        self.entries
            .iter()
            .find(|entry| entry.canonical_name == canonical_name)
            .map(|entry| &entry.tensor)
            .ok_or(OperatorError::DimensionMismatch)
    }
}

#[derive(Debug)]
pub(in crate::engine) struct BlockForwardState<Element: KernelStorage> {
    pub(in crate::engine) block_number: usize,
    pub(in crate::engine) normalization: RmsNormForwardResult<Element>,
    pub(in crate::engine) up_projection: MatrixMultiplicationResult<Element>,
    pub(in crate::engine) gate_projection: MatrixMultiplicationResult<Element>,
    pub(in crate::engine) gated_activation: Tensor<Element>,
    pub(in crate::engine) next_residual_stream: Tensor<Element>,
}

#[derive(Debug)]
pub(in crate::engine) enum OutputProjection<Element: KernelStorage> {
    Matrix(MatrixMultiplicationResult<Element>),
    Dense(DenseForwardResult<Element>),
}

impl<Element: KernelStorage> OutputProjection<Element> {
    pub(in crate::engine) fn into_result(self) -> Tensor<Element> {
        match self {
            Self::Matrix(result) => result.into_result(),
            Self::Dense(result) => result.into_result(),
        }
    }

    pub(in crate::engine) const fn result(&self) -> &Tensor<Element> {
        match self {
            Self::Matrix(result) => result.result(),
            Self::Dense(result) => result.result(),
        }
    }
}

#[derive(Debug)]
pub(in crate::engine) struct ForwardState<Element: KernelStorage> {
    pub(in crate::engine) workload: WorkloadConfiguration,
    pub(in crate::engine) parameter_generation_id: String,
    pub(in crate::engine) batch_identity: String,
    pub(in crate::engine) profile: EducationalExecutionProfile,
    pub(in crate::engine) compute_parameters: ComputeParameterRegistry<Element>,
    pub(in crate::engine) compute_input: Tensor<Element>,
    pub(in crate::engine) input_projection: MatrixMultiplicationResult<Element>,
    pub(in crate::engine) blocks: Box<[BlockForwardState<Element>]>,
    pub(in crate::engine) final_normalization: RmsNormForwardResult<Element>,
    pub(in crate::engine) output_projection: OutputProjection<Element>,
}

impl<Element: KernelStorage> ForwardState<Element> {
    pub(in crate::engine) fn output_view(&self) -> Result<TensorView<'_, Element>, OperatorError> {
        self.output_projection
            .result()
            .view()
            .map_err(|_| OperatorError::UnsupportedViewOrDType)
    }

    pub(in crate::engine) fn residual_stream(
        &self,
        block_number: usize,
    ) -> Result<&Tensor<Element>, OperatorError> {
        if block_number == 0 {
            return Ok(self.input_projection.result());
        }
        self.blocks
            .get(block_number - 1)
            .map(|block| &block.next_residual_stream)
            .ok_or(OperatorError::DimensionMismatch)
    }

    pub(in crate::engine) fn final_residual_stream(
        &self,
    ) -> Result<&Tensor<Element>, OperatorError> {
        self.blocks
            .last()
            .map(|block| &block.next_residual_stream)
            .ok_or(OperatorError::DimensionMismatch)
    }
}

#[derive(Clone, Debug)]
pub(in crate::engine) enum RetainedForwardState {
    Binary32(Arc<ForwardState<f32>>),
    BFloat16(Arc<ForwardState<BFloat16>>),
}

/// Allocation identity only: a reverse result does not prolong intermediate tensor residency.
#[derive(Debug)]
pub(in crate::engine) enum ForwardSourceIdentity {
    Binary32(Weak<ForwardState<f32>>),
    BFloat16(Weak<ForwardState<BFloat16>>),
}

impl ForwardSourceIdentity {
    pub(in crate::engine) fn from_state(state: &RetainedForwardState) -> Self {
        match state {
            RetainedForwardState::Binary32(state) => Self::Binary32(Arc::downgrade(state)),
            RetainedForwardState::BFloat16(state) => Self::BFloat16(Arc::downgrade(state)),
        }
    }

    pub(in crate::engine) fn authenticates(&self, state: &RetainedForwardState) -> bool {
        match (self, state) {
            (Self::Binary32(source), RetainedForwardState::Binary32(state)) => {
                source.ptr_eq(&Arc::downgrade(state))
            }
            (Self::BFloat16(source), RetainedForwardState::BFloat16(state)) => {
                source.ptr_eq(&Arc::downgrade(state))
            }
            _ => false,
        }
    }
}

impl RetainedForwardState {
    pub(in crate::engine) fn workload(&self) -> WorkloadConfiguration {
        match self {
            Self::Binary32(state) => state.workload,
            Self::BFloat16(state) => state.workload,
        }
    }

    pub(in crate::engine) const fn profile(&self) -> EducationalExecutionProfile {
        match self {
            Self::Binary32(_) => EducationalExecutionProfile::Binary32Diagnostic,
            Self::BFloat16(_) => EducationalExecutionProfile::BFloat16Conformance,
        }
    }

    pub(in crate::engine) fn parameter_generation_id(&self) -> &str {
        match self {
            Self::Binary32(state) => &state.parameter_generation_id,
            Self::BFloat16(state) => &state.parameter_generation_id,
        }
    }

    pub(in crate::engine) fn batch_identity(&self) -> &str {
        match self {
            Self::Binary32(state) => &state.batch_identity,
            Self::BFloat16(state) => &state.batch_identity,
        }
    }

    pub(in crate::engine) fn same_allocation(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Binary32(left), Self::Binary32(right)) => Arc::ptr_eq(left, right),
            (Self::BFloat16(left), Self::BFloat16(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}
