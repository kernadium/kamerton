//! Private rank-erased parameter leaves and resident tape retained for rust_burn reverse.

use burn::tensor::{Bool, DType, Gradients, Tensor, Transaction};
use kamerton_contracts::v1::TensorShape;

use super::super::BurnParameterRegistry;
use super::super::projection::ProjectionContext;
use super::{BurnGraphForwardError, graph::GraphDimensions};

#[derive(Debug)]
pub(in crate::engine) struct RetainedGraph {
    input: Tensor<2>,
    prediction: Tensor<2>,
    finite_rows: Option<Tensor<2, Bool>>,
    parameter_leaves: Box<[ParameterLeaf]>,
    matmul_failures: ProjectionContext,
    diagnostic_tape: Option<super::super::diagnostic_tape::DiagnosticTape>,
    cache_tape: Option<super::super::activation_cache_tape::CacheTape>,
}

impl RetainedGraph {
    pub(super) const fn new(
        input: Tensor<2>,
        prediction: Tensor<2>,
        finite_rows: Option<Tensor<2, Bool>>,
        parameter_leaves: Box<[ParameterLeaf]>,
        matmul_failures: ProjectionContext,
        diagnostic_tape: Option<super::super::diagnostic_tape::DiagnosticTape>,
        cache_tape: Option<super::super::activation_cache_tape::CacheTape>,
    ) -> Self {
        Self {
            input,
            prediction,
            finite_rows,
            parameter_leaves,
            matmul_failures,
            diagnostic_tape,
            cache_tape,
        }
    }

    pub(in crate::engine) const fn matmul_failures(&self) -> &ProjectionContext {
        &self.matmul_failures
    }

    pub(super) fn validate(
        &self,
        parameters: &BurnParameterRegistry,
        dimensions: GraphDimensions,
    ) -> Result<(), BurnGraphForwardError> {
        if !matches!(self.input.dtype(), DType::BF16 | DType::F32)
            || self.input.dims() != [dimensions.batch_size, dimensions.input_width]
            || self.prediction.dtype() != self.input.dtype()
            || self.prediction.dims() != [dimensions.batch_size, dimensions.output_width]
            || self.parameter_leaves.len() != parameters.len()
        {
            return Err(BurnGraphForwardError::RetainedStateMismatch);
        }
        for (leaf, entry) in self.parameter_leaves.iter().zip(parameters.entries()) {
            if leaf.canonical_name != entry.canonical_name()
                || leaf.data_type() != DType::F32
                || leaf.dimensions().as_slice() != host_dimensions(entry.shape())?.as_slice()
            {
                return Err(BurnGraphForwardError::RetainedStateMismatch);
            }
        }
        self.require_diagnostic_tape(dimensions)?;
        Ok(())
    }

    fn require_diagnostic_tape(
        &self,
        dimensions: GraphDimensions,
    ) -> Result<(), BurnGraphForwardError> {
        if self.diagnostic_tape.as_ref().is_none_or(|tape| {
            tape.require_shapes(
                dimensions.batch_size,
                dimensions.model_width,
                dimensions.intermediate_width,
                dimensions.block_count,
                self.input.dtype(),
            )
        }) {
            Ok(())
        } else {
            Err(BurnGraphForwardError::RetainedStateMismatch)
        }
    }

    pub(in crate::engine) const fn input(&self) -> &Tensor<2> {
        &self.input
    }

    pub(in crate::engine) const fn prediction(&self) -> &Tensor<2> {
        &self.prediction
    }

    /// Whether the statistics of each row are finite; a graph restored from stored outputs has
    /// none, because the host has read and checked every one of those outputs.
    pub(in crate::engine) const fn finite_rows(&self) -> Option<&Tensor<2, Bool>> {
        self.finite_rows.as_ref()
    }

    pub(in crate::engine) const fn parameter_leaves(&self) -> &[ParameterLeaf] {
        &self.parameter_leaves
    }

    pub(crate) fn diagnostic_tape(&self) -> Option<&super::super::diagnostic_tape::DiagnosticTape> {
        self.diagnostic_tape.as_ref()
    }

    pub(super) const fn cache_tape(
        &self,
    ) -> Option<&super::super::activation_cache_tape::CacheTape> {
        self.cache_tape.as_ref()
    }
}

#[derive(Debug)]
pub(in crate::engine) struct ParameterLeaf {
    canonical_name: String,
    tensor: RankedTensor,
}

impl ParameterLeaf {
    pub(super) const fn rank_one(canonical_name: String, tensor: Tensor<1>) -> Self {
        Self {
            canonical_name,
            tensor: RankedTensor::RankOne(tensor),
        }
    }

    pub(super) const fn rank_two(canonical_name: String, tensor: Tensor<2>) -> Self {
        Self {
            canonical_name,
            tensor: RankedTensor::RankTwo(tensor),
        }
    }

    fn data_type(&self) -> DType {
        self.tensor.data_type()
    }

    fn dimensions(&self) -> Vec<usize> {
        self.tensor.dimensions()
    }

    pub(in crate::engine) fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    pub(in crate::engine) fn gradient(&self, gradients: &Gradients) -> Option<RankedTensor> {
        match &self.tensor {
            RankedTensor::RankOne(tensor) => tensor.grad(gradients).map(RankedTensor::RankOne),
            RankedTensor::RankTwo(tensor) => tensor.grad(gradients).map(RankedTensor::RankTwo),
        }
    }
}

#[derive(Debug)]
pub(crate) enum RankedTensor {
    RankOne(Tensor<1>),
    RankTwo(Tensor<2>),
}

impl RankedTensor {
    pub(crate) fn data_type(&self) -> DType {
        match self {
            Self::RankOne(tensor) => tensor.dtype(),
            Self::RankTwo(tensor) => tensor.dtype(),
        }
    }

    pub(crate) fn dimensions(&self) -> Vec<usize> {
        match self {
            Self::RankOne(tensor) => tensor.dims().to_vec(),
            Self::RankTwo(tensor) => tensor.dims().to_vec(),
        }
    }

    pub(crate) fn without_tape(self) -> Self {
        match self {
            Self::RankOne(tensor) => Self::RankOne(tensor.without_autodiff()),
            Self::RankTwo(tensor) => Self::RankTwo(tensor.without_autodiff()),
        }
    }

    pub(crate) fn register(&self, transaction: Transaction) -> Transaction {
        match self {
            Self::RankOne(tensor) => transaction.register(tensor.clone()),
            Self::RankTwo(tensor) => transaction.register(tensor.clone()),
        }
    }
}

fn host_dimensions(shape: &TensorShape) -> Result<Vec<usize>, BurnGraphForwardError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(shape.rank())
        .map_err(|_error| BurnGraphForwardError::AllocationFailed)?;
    for dimension in shape.dimensions() {
        result.push(
            usize::try_from(*dimension)
                .map_err(|_error| BurnGraphForwardError::RetainedStateMismatch)?,
        );
    }
    Ok(result)
}
