//! Exact ascending GRAPH-001 orchestration over retained CubeCL device tensors.

use std::sync::Arc;

use cubecl::prelude::Client;
use kamerton_configuration::{ModelConfiguration, WorkloadConfiguration};
use kamerton_contracts::v1::TensorShape;

use crate::graph_support::PassStatus;
use crate::host_boundary::{RankTwoHostShape, require_count, validate_host_values};
use crate::{CubeClGraphStage, CubeClGraphTensorRole};

use super::activation_cache::{ActivationCacheBuilder, copy_text};
use super::forward_state::{BlockForwardState, ForwardState, ResidentTensor};
use super::graph_storage::GraphStorageDataType;
use super::{CubeClGraphForwardError, InitializedCubeClEngine};
use parameters::Parameters;

#[path = "forward/normalization.rs"]
mod normalization;
#[path = "forward/operations.rs"]
mod operations;
#[path = "forward/output.rs"]
mod output;
#[path = "forward/parameters.rs"]
pub(super) mod parameters;
#[path = "forward/prediction.rs"]
mod prediction;
pub(super) use prediction::predict_prepared;
#[cfg(test)]
#[path = "forward/when_bfloat16_stores_are_single_tests.rs"]
mod when_bfloat16_stores_are_single_tests;

use normalization::rms_norm_operand as rms_norm;
/// The graph's residual store, shared with the executed capability witnesses.
pub(super) use operations::residual;
use operations::{dense_shape, dimension, project, silu, swiglu, vector_shape};
use output::execute_output;
pub(super) use output::publish_prediction;

/// One immutable prediction tied to the exact engine-private one-use forward authority.
pub struct CubeClGraphForwardResult<Values = Box<[f32]>> {
    pub(super) state: Arc<ForwardState>,
    pub(super) values: Values,
}

impl<Values: Clone> Clone for CubeClGraphForwardResult<Values> {
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
            values: self.values.clone(),
        }
    }
}

impl<Values> CubeClGraphForwardResult<Values> {
    /// Returns the fresh canonical prediction shape.
    #[must_use]
    pub fn output_shape(&self) -> &TensorShape {
        self.state.prediction().shape()
    }

    /// Returns the exact parameter generation consumed by this forward execution.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        self.state.parameter_generation_id.as_str()
    }

    /// Returns the exact input-batch identity authenticated by this prediction.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.state.batch_identity
    }
}

impl CubeClGraphForwardResult {
    /// Returns the synchronized finite prediction values in canonical row-major order.
    #[must_use]
    pub fn output_values(&self) -> &[f32] {
        &self.values
    }
}

/// Executes the complete bias-free Pre-RMSNorm SwiGLU trunk and configured output head.
///
/// Input is validated before upload. Every operator writes fresh device storage and launches a
/// deterministic device-side finite-status check; the pass reads all its checks together once,
/// after its last operator. The complete prediction is read once at its public boundary. The
/// completed state and ordered activation cache replace no engine field until that prediction
/// succeeds. One successful call therefore creates one unconsumed forward authority; another
/// forward is refused until a future matching backward operation consumes it.
///
/// A bf16 compute/storage request stores every declared activation once as an exact bfloat16
/// encoding (NUMERICS-001): compute parameters are rounded in, evaluation and
/// accumulation are binary32, RMS statistics are binary32, SiLU stays wide scratch, and a biased
/// output head adds its rounded-in bias to the wide dot product before its one prediction store.
/// The public prediction read widens only that final stored tensor. The route remains untuned,
/// arithmetic-unattested and unregistered.
///
/// # Errors
///
/// Returns a typed input, cache, parameter-registry, allocation, launch, synchronization,
/// readback, or nonfinite refusal without publishing partial state or a partial prediction.
pub fn forward(
    engine: &mut InitializedCubeClEngine,
    workload: WorkloadConfiguration,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
) -> Result<CubeClGraphForwardResult, CubeClGraphForwardError> {
    forward_with(
        engine,
        workload,
        input_shape,
        input_values,
        batch_identity,
        publish_prediction,
    )
}

/// Executes identical graph stores while keeping the prediction on device for private training.
pub(crate) fn forward_resident(
    engine: &mut InitializedCubeClEngine,
    workload: WorkloadConfiguration,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
) -> Result<CubeClGraphForwardResult<()>, CubeClGraphForwardError> {
    forward_with(
        engine,
        workload,
        input_shape,
        input_values,
        batch_identity,
        |_, _, _| Ok(()),
    )
}

fn forward_with<Values>(
    engine: &mut InitializedCubeClEngine,
    workload: WorkloadConfiguration,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
    publish: impl FnOnce(
        &Client,
        &crate::engine::completion::CubeClCompletionSlot,
        &ResidentTensor,
    ) -> Result<Values, CubeClGraphForwardError>,
) -> Result<CubeClGraphForwardResult<Values>, CubeClGraphForwardError> {
    if engine.forward_state.is_some() || engine.activation_cache.is_some() {
        return Err(CubeClGraphForwardError::OutstandingForwardAuthority);
    }
    let mut cache =
        ActivationCacheBuilder::new(engine.parameter_registry.generation_id(), batch_identity)?;
    let request = ForwardRequest {
        input_shape,
        input_values,
        batch_identity,
    };
    let status = PassStatus::default();
    let parameters = Parameters::ordinary(&engine.parameter_registry);
    let pass = ForwardPass {
        client: &engine.client,
        status: &status,
        parameters: &parameters,
        model: engine.model_configuration,
        workload,
    };
    let executed = execute(pass, engine.graph_storage, request, &mut cache);
    // A failed check is reported before any later refusal of the same pass, as it happened first.
    status.finish(&engine.client)?;
    let state = executed?;
    state.validate()?;
    let cache = cache.finish();
    let expected_cache_record_count = state
        .expected_cache_record_count()
        .ok_or(CubeClGraphForwardError::RetainedStateMismatch)?;
    if cache.parameter_generation_id() != state.parameter_generation_id.as_str()
        || cache.batch_identity() != state.batch_identity
        || cache.len() != expected_cache_record_count
    {
        return Err(CubeClGraphForwardError::RetainedStateMismatch);
    }
    let values = publish(&engine.client, engine.completion(), state.prediction())?;
    let state = Arc::new(state);
    engine.activation_cache = Some(cache);
    engine.forward_state = Some(state.clone());
    Ok(CubeClGraphForwardResult { state, values })
}

#[derive(Clone, Copy)]
struct ForwardRequest<'storage> {
    input_shape: &'storage TensorShape,
    input_values: &'storage [f32],
    batch_identity: &'storage str,
}

/// What every operator of one forward pass shares: the device, the pass's launched status checks,
/// the parameters it reads, and its model and workload.
#[derive(Clone, Copy)]
pub(super) struct ForwardPass<'pass> {
    pub(super) client: &'pass Client,
    pub(super) status: &'pass PassStatus,
    pub(super) parameters: &'pass Parameters<'pass>,
    pub(super) model: ModelConfiguration,
    pub(super) workload: WorkloadConfiguration,
}

impl ForwardPass<'_> {
    fn project(
        &self,
        input: &ResidentTensor,
        weight_name: &str,
        shape: &kamerton_contracts::v1::DenseProjectionShape,
        stage: CubeClGraphStage,
    ) -> Result<operations::ProjectionForwardState, CubeClGraphForwardError> {
        project(
            self.client,
            self.status,
            self.parameters,
            input,
            weight_name,
            shape,
            stage,
        )
    }
}

/// Launches every operator of one pass; the caller reads `status` once when this returns.
fn execute(
    pass: ForwardPass<'_>,
    graph_storage: GraphStorageDataType,
    request: ForwardRequest<'_>,
    cache: &mut ActivationCacheBuilder,
) -> Result<ForwardState, CubeClGraphForwardError> {
    let ForwardPass {
        client,
        status,
        parameters,
        model,
        workload,
    } = pass;
    let input = admit_input(
        pass,
        request.input_shape,
        request.input_values,
        graph_storage,
    )?;
    let input_projection_shape = dense_shape(
        workload.batch_size(),
        model.input_width(),
        model.model_width(),
    )?;
    let input_projection = project(
        client,
        status,
        parameters,
        &input,
        "input_projection.weight",
        &input_projection_shape,
        CubeClGraphStage::InputProjection,
    )?;
    let blocks = execute_blocks(pass, &input_projection.projection, cache)?;
    let final_residual_stream = blocks
        .last()
        .map(|block| &block.next_residual_stream)
        .ok_or(CubeClGraphForwardError::RetainedStateMismatch)?;
    let final_scale_shape = vector_shape(model.model_width())?;
    let final_normalization = rms_norm(
        client,
        status,
        final_residual_stream,
        &parameters.operand(
            client,
            status,
            "final_normalization.normalization_scale",
            &final_scale_shape,
            graph_storage,
            CubeClGraphStage::RmsNormalized,
        )?,
        model.rms_epsilon(),
    )?;
    cache.record("final_normalization")?;
    let output = execute_output(pass, &final_normalization.normalized, cache)?;
    Ok(ForwardState {
        workload,
        parameter_generation_id: parameters.generation_id().clone(),
        batch_identity: copy_text(request.batch_identity)?,
        input,
        input_projection_compute_weight: input_projection.compute_weight,
        input_projection: input_projection.projection,
        blocks: blocks.into_boxed_slice(),
        final_normalization,
        output,
    })
}

fn admit_input(
    pass: ForwardPass<'_>,
    input_shape: &TensorShape,
    input_values: &[f32],
    storage_data_type: GraphStorageDataType,
) -> Result<ResidentTensor, CubeClGraphForwardError> {
    let shape = RankTwoHostShape::new(input_shape, CubeClGraphTensorRole::DenseInput)?;
    let expected_batch_size = dimension(pass.workload.batch_size())?;
    let expected_input_width = dimension(pass.model.input_width())?;
    let actual = input_shape.dimensions();
    if actual != [expected_batch_size, expected_input_width] {
        return Err(CubeClGraphForwardError::InputShapeMismatch {
            expected_batch_size,
            expected_input_width,
            actual_batch_size: actual[0],
            actual_input_width: actual[1],
        });
    }
    require_count(
        CubeClGraphTensorRole::DenseInput,
        shape.element_count(),
        input_values.len(),
    )?;
    validate_host_values(CubeClGraphTensorRole::DenseInput, input_values)?;
    let tensor = storage_data_type.upload_in_pass(
        pass.client,
        pass.status,
        &shape.matrix_dimensions(),
        input_values,
        CubeClGraphStage::InputProjection,
    )?;
    Ok(ResidentTensor::new(
        input_shape.clone(),
        tensor,
        storage_data_type,
    ))
}

fn execute_blocks(
    pass: ForwardPass<'_>,
    input_projection: &ResidentTensor,
    cache: &mut ActivationCacheBuilder,
) -> Result<Vec<BlockForwardState>, CubeClGraphForwardError> {
    let block_count = usize::try_from(pass.model.block_count())
        .map_err(|_| CubeClGraphForwardError::RetainedStateMismatch)?;
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(block_count)
        .map_err(|_| CubeClGraphForwardError::AllocationFailed)?;
    for block_number in 0..block_count {
        let residual_stream = blocks
            .last()
            .map_or(input_projection, |block: &BlockForwardState| {
                &block.next_residual_stream
            });
        let block = execute_block(pass, residual_stream, block_number, cache)?;
        blocks.push(block);
    }
    Ok(blocks)
}

fn execute_block(
    pass: ForwardPass<'_>,
    residual_stream: &ResidentTensor,
    block_number: usize,
    cache: &mut ActivationCacheBuilder,
) -> Result<BlockForwardState, CubeClGraphForwardError> {
    let prefix = format!("blocks.{block_number:08}.");
    let normalization_scale_shape = vector_shape(pass.model.model_width())?;
    let normalization = rms_norm(
        pass.client,
        pass.status,
        residual_stream,
        &pass.parameters.operand(
            pass.client,
            pass.status,
            &format!("{prefix}normalization_scale"),
            &normalization_scale_shape,
            residual_stream.storage_data_type(),
            CubeClGraphStage::RmsNormalized,
        )?,
        pass.model.rms_epsilon(),
    )?;
    cache.record(&format!("{prefix}normalization"))?;

    let branch_shape = dense_shape(
        pass.workload.batch_size(),
        pass.model.model_width(),
        pass.model.intermediate_width(),
    )?;
    let up_projection = pass.project(
        &normalization.normalized,
        &format!("{prefix}up_projection.weight"),
        &branch_shape,
        CubeClGraphStage::UpProjection,
    )?;
    let gate_projection = pass.project(
        &normalization.normalized,
        &format!("{prefix}gate_projection.weight"),
        &branch_shape,
        CubeClGraphStage::GateProjection,
    )?;
    let silu_gate = silu(pass.client, pass.status, &gate_projection.projection)?;
    cache.record(&format!("{prefix}silu"))?;
    let gated_activation = swiglu(
        pass.client,
        pass.status,
        &up_projection.projection,
        &silu_gate,
    )?;
    cache.record(&format!("{prefix}swiglu"))?;

    let down_shape = dense_shape(
        pass.workload.batch_size(),
        pass.model.intermediate_width(),
        pass.model.model_width(),
    )?;
    let down_projection = pass.project(
        &gated_activation,
        &format!("{prefix}down_projection.weight"),
        &down_shape,
        CubeClGraphStage::DownProjection,
    )?;
    let next_residual_stream = residual(
        pass.client,
        pass.status,
        residual_stream,
        &down_projection.projection,
    )?;
    Ok(BlockForwardState {
        block_number,
        normalization,
        up_projection_compute_weight: up_projection.compute_weight,
        up_projection: up_projection.projection,
        gate_projection_compute_weight: gate_projection.compute_weight,
        gate_projection: gate_projection.projection,
        silu_gate,
        gated_activation,
        down_projection_compute_weight: down_projection.compute_weight,
        down_projection: down_projection.projection,
        next_residual_stream,
    })
}
