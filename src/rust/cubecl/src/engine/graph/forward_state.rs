//! Private device tensors retained by one complete rust_cubecl forward authority.
use cubecl::std::tensor::TensorHandle;
use kamerton_configuration::WorkloadConfiguration;
use kamerton_contracts::v1::TensorShape;

use super::graph_storage::GraphStorageDataType;
use super::{CubeClGraphForwardError, CubeClParameterGenerationId};

pub(super) struct ResidentTensor {
    shape: TensorShape,
    tensor: TensorHandle,
    storage_data_type: GraphStorageDataType,
}

impl ResidentTensor {
    pub(super) const fn new(
        shape: TensorShape,
        tensor: TensorHandle,
        storage_data_type: GraphStorageDataType,
    ) -> Self {
        Self {
            shape,
            tensor,
            storage_data_type,
        }
    }

    pub(super) const fn binary32(shape: TensorShape, tensor: TensorHandle) -> Self {
        Self::new(shape, tensor, GraphStorageDataType::Binary32)
    }

    pub(super) const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    pub(super) const fn tensor(&self) -> &TensorHandle {
        &self.tensor
    }

    pub(super) const fn storage_data_type(&self) -> GraphStorageDataType {
        self.storage_data_type
    }

    pub(super) fn is_consistent(&self) -> bool {
        if !self.storage_data_type.matches(&self.tensor)
            || self.tensor.shape().len() != self.shape.rank()
        {
            return false;
        }
        self.shape
            .dimensions()
            .iter()
            .zip(self.tensor.shape().iter())
            .all(|(expected, actual)| usize::try_from(*expected) == Ok(*actual))
    }
}

pub(super) struct RmsForwardState {
    pub(super) normalization_scale: ResidentTensor,
    pub(super) mean_square: ResidentTensor,
    pub(super) inverse_root_mean_square: ResidentTensor,
    pub(super) normalized: ResidentTensor,
}

impl RmsForwardState {
    pub(super) fn is_consistent(&self, storage_data_type: GraphStorageDataType) -> bool {
        self.normalization_scale.is_consistent()
            && self.mean_square.is_consistent()
            && self.inverse_root_mean_square.is_consistent()
            && self.normalized.is_consistent()
            && self.normalization_scale.storage_data_type() == storage_data_type
            && self.mean_square.storage_data_type() == GraphStorageDataType::Binary32
            && self.inverse_root_mean_square.storage_data_type() == GraphStorageDataType::Binary32
            && self.normalized.storage_data_type() == storage_data_type
    }
}

pub(super) struct BlockForwardState {
    pub(super) block_number: usize,
    pub(super) normalization: RmsForwardState,
    pub(super) up_projection_compute_weight: ResidentTensor,
    pub(super) up_projection: ResidentTensor,
    pub(super) gate_projection_compute_weight: ResidentTensor,
    pub(super) gate_projection: ResidentTensor,
    pub(super) silu_gate: ResidentTensor,
    pub(super) gated_activation: ResidentTensor,
    pub(super) down_projection_compute_weight: ResidentTensor,
    pub(super) down_projection: ResidentTensor,
    pub(super) next_residual_stream: ResidentTensor,
}

impl BlockForwardState {
    pub(super) fn is_consistent(
        &self,
        expected_block_number: usize,
        storage_data_type: GraphStorageDataType,
    ) -> bool {
        self.block_number == expected_block_number
            && self.normalization.is_consistent(storage_data_type)
            && self.tensors_are_consistent()
            && self.activation_storage_is_consistent(storage_data_type)
    }

    fn tensors_are_consistent(&self) -> bool {
        [
            &self.up_projection_compute_weight,
            &self.up_projection,
            &self.gate_projection_compute_weight,
            &self.gate_projection,
            &self.silu_gate,
            &self.gated_activation,
            &self.down_projection_compute_weight,
            &self.down_projection,
            &self.next_residual_stream,
        ]
        .into_iter()
        .all(ResidentTensor::is_consistent)
    }

    /// Every declared store uses the graph storage; SiLU is wide binary32 scratch in every mode.
    fn activation_storage_is_consistent(&self, storage_data_type: GraphStorageDataType) -> bool {
        self.silu_gate.storage_data_type() == GraphStorageDataType::Binary32
            && [
                &self.up_projection_compute_weight,
                &self.up_projection,
                &self.gate_projection_compute_weight,
                &self.gate_projection,
                &self.gated_activation,
                &self.down_projection_compute_weight,
                &self.down_projection,
                &self.next_residual_stream,
            ]
            .into_iter()
            .all(|tensor| tensor.storage_data_type() == storage_data_type)
    }
}

pub(super) struct PublishedTensor<Values = Box<[f32]>> {
    resident: ResidentTensor,
    values: Values,
}

impl PublishedTensor {
    pub(super) fn new(resident: ResidentTensor, values: Vec<f32>) -> Self {
        Self {
            resident,
            values: values.into_boxed_slice(),
        }
    }

    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
}

impl<Values> PublishedTensor<Values> {
    pub(super) const fn retained(resident: ResidentTensor, values: Values) -> Self {
        Self { resident, values }
    }

    pub(super) const fn shape(&self) -> &TensorShape {
        self.resident.shape()
    }

    pub(super) const fn tensor(&self) -> &TensorHandle {
        self.resident.tensor()
    }
}

pub(super) enum OutputForwardState {
    Biasless {
        compute_weight: ResidentTensor,
        prediction: ResidentTensor,
    },
    Biased {
        compute_weight: ResidentTensor,
        projection: ResidentTensor,
        prediction: ResidentTensor,
    },
}

impl OutputForwardState {
    pub(super) const fn prediction(&self) -> &ResidentTensor {
        match self {
            Self::Biasless { prediction, .. } | Self::Biased { prediction, .. } => prediction,
        }
    }

    pub(super) const fn compute_weight(&self) -> &ResidentTensor {
        match self {
            Self::Biasless { compute_weight, .. } | Self::Biased { compute_weight, .. } => {
                compute_weight
            }
        }
    }

    fn is_consistent(&self, storage_data_type: GraphStorageDataType) -> bool {
        let head_is_consistent = |compute_weight: &ResidentTensor, prediction: &ResidentTensor| {
            compute_weight.is_consistent()
                && prediction.is_consistent()
                && compute_weight.storage_data_type() == storage_data_type
                && prediction.storage_data_type() == storage_data_type
        };
        match self {
            Self::Biasless {
                compute_weight,
                prediction,
            } => head_is_consistent(compute_weight, prediction),
            Self::Biased {
                compute_weight,
                projection,
                prediction,
            } => {
                head_is_consistent(compute_weight, prediction)
                    && projection.is_consistent()
                    && projection.storage_data_type() == GraphStorageDataType::Binary32
            }
        }
    }

    const fn records_dense_cache(&self) -> bool {
        matches!(self, Self::Biased { .. })
    }
}

pub(super) struct ForwardState {
    pub(super) workload: WorkloadConfiguration,
    pub(super) parameter_generation_id: CubeClParameterGenerationId,
    pub(super) batch_identity: String,
    pub(super) input: ResidentTensor,
    pub(super) input_projection_compute_weight: ResidentTensor,
    pub(super) input_projection: ResidentTensor,
    pub(super) blocks: Box<[BlockForwardState]>,
    pub(super) final_normalization: RmsForwardState,
    pub(super) output: OutputForwardState,
}

impl ForwardState {
    pub(super) fn validate(&self) -> Result<(), CubeClGraphForwardError> {
        let storage_data_type = self.input.storage_data_type();
        let blocks_are_consistent = self
            .blocks
            .iter()
            .enumerate()
            .all(|(block_number, block)| block.is_consistent(block_number, storage_data_type));
        if self.input.is_consistent()
            && self.input_projection_storage_is_consistent()
            && blocks_are_consistent
            && self.final_normalization.is_consistent(storage_data_type)
            && self.output.is_consistent(storage_data_type)
        {
            Ok(())
        } else {
            Err(CubeClGraphForwardError::RetainedStateMismatch)
        }
    }

    fn input_projection_storage_is_consistent(&self) -> bool {
        let storage_data_type = self.input.storage_data_type();
        self.input_projection_compute_weight.is_consistent()
            && self.input_projection.is_consistent()
            && self.input_projection_compute_weight.storage_data_type() == storage_data_type
            && self.input_projection.storage_data_type() == storage_data_type
    }

    pub(super) const fn prediction(&self) -> &ResidentTensor {
        self.output.prediction()
    }

    pub(super) fn residual_stream(&self, block_number: usize) -> Option<&ResidentTensor> {
        if block_number == 0 {
            Some(&self.input_projection)
        } else {
            self.blocks
                .get(block_number.checked_sub(1)?)
                .map(|block| &block.next_residual_stream)
        }
    }

    pub(super) fn final_normalization_input(&self) -> Option<&ResidentTensor> {
        self.blocks.last().map(|block| &block.next_residual_stream)
    }

    pub(super) fn expected_cache_record_count(&self) -> Option<usize> {
        self.blocks
            .len()
            .checked_mul(3)?
            .checked_add(1 + usize::from(self.output.records_dense_cache()))
    }
}
