//! Explicit diagnostic-only materialization of one retained forward graph.

use cubecl::prelude::Client;

use crate::host_boundary::RankTwoHostShape;
use crate::{CubeClGraphError, CubeClGraphStage, CubeClGraphTensorRole};

use super::forward_state::ResidentTensor;
use super::{CubeClGraphBackwardResult, CubeClGraphForwardResult, InitializedCubeClEngine};

pub(crate) struct CubeClDiagnosticMatrixReadback {
    pub(crate) row_count: usize,
    pub(crate) column_count: usize,
    pub(crate) values: Vec<f32>,
}

pub(crate) struct CubeClDiagnosticBlockReadback {
    pub(crate) gated_activation: CubeClDiagnosticMatrixReadback,
    pub(crate) gate_projection: CubeClDiagnosticMatrixReadback,
    pub(crate) next_residual_stream: CubeClDiagnosticMatrixReadback,
}

pub(crate) struct CubeClDiagnosticGraphReadback {
    pub(crate) batch_identity: String,
    pub(crate) blocks: Vec<CubeClDiagnosticBlockReadback>,
    pub(crate) final_activation: CubeClDiagnosticMatrixReadback,
}

pub(crate) struct CubeClDiagnosticReverseReadback {
    pub(crate) neurons: Vec<CubeClDiagnosticMatrixReadback>,
    pub(crate) layers: Vec<CubeClDiagnosticMatrixReadback>,
    pub(crate) per_sample_losses: Vec<f32>,
    pub(crate) output_gradient: CubeClDiagnosticMatrixReadback,
}

pub(crate) fn materialize_diagnostic_reverse(
    engine: &InitializedCubeClEngine,
    forward: &CubeClGraphForwardResult,
    backward: &CubeClGraphBackwardResult,
) -> Result<Option<CubeClDiagnosticReverseReadback>, CubeClDiagnosticGraphReadbackError> {
    if forward.state.parameter_generation_id != *engine.parameter_registry.generation_id()
        || !backward.matches_forward(forward)
    {
        return Err(CubeClDiagnosticGraphReadbackError::AuthorityMismatch);
    }
    let Some(retained) = &backward.diagnostics else {
        return Ok(None);
    };
    if retained.neurons.len() != forward.state.blocks.len()
        || retained.layers.len() != forward.state.blocks.len() + 1
    {
        return Err(CubeClDiagnosticGraphReadbackError::AuthorityMismatch);
    }
    let materialize = |items: &[Option<ResidentTensor>]| {
        let mut matrices = Vec::new();
        matrices
            .try_reserve_exact(items.len())
            .map_err(|_| CubeClDiagnosticGraphReadbackError::AllocationFailed)?;
        for item in items {
            let item = item
                .as_ref()
                .ok_or(CubeClDiagnosticGraphReadbackError::AuthorityMismatch)?;
            matrices.push(materialize_matrix(
                &engine.client,
                item,
                CubeClGraphStage::ResidualStreamGradient,
            )?);
        }
        Ok::<_, CubeClDiagnosticGraphReadbackError>(matrices)
    };
    let losses = retained
        .per_sample_losses
        .as_ref()
        .ok_or(CubeClDiagnosticGraphReadbackError::AuthorityMismatch)?;
    let batch = forward.state.input.shape().dimensions()[0] as usize;
    if losses.shape().dimensions() != [batch as u64] {
        return Err(CubeClDiagnosticGraphReadbackError::AuthorityMismatch);
    }
    let per_sample_losses = losses
        .storage_data_type()
        .read_as_binary32(
            &engine.client,
            losses.tensor(),
            &[batch],
            match forward.state.workload.loss_identity() {
                Some(kamerton_configuration::LossIdentity::SoftmaxCrossEntropy) => {
                    CubeClGraphStage::SoftmaxRowLoss
                }
                _ => CubeClGraphStage::MeanSquaredErrorLoss,
            },
        )
        .map_err(CubeClDiagnosticGraphReadbackError::Graph)?;
    Ok(Some(CubeClDiagnosticReverseReadback {
        neurons: materialize(&retained.neurons)?,
        layers: materialize(&retained.layers)?,
        per_sample_losses,
        output_gradient: materialize_output_gradient(engine, forward, retained)?,
    }))
}

fn materialize_output_gradient(
    engine: &InitializedCubeClEngine,
    forward: &CubeClGraphForwardResult,
    retained: &super::reverse_diagnostic::ReverseDiagnosticState,
) -> Result<CubeClDiagnosticMatrixReadback, CubeClDiagnosticGraphReadbackError> {
    let output = retained
        .output_gradient
        .as_ref()
        .ok_or(CubeClDiagnosticGraphReadbackError::AuthorityMismatch)?;
    if output.shape() != forward.state.prediction().shape() {
        return Err(CubeClDiagnosticGraphReadbackError::AuthorityMismatch);
    }
    let stage = match forward.state.workload.loss_identity() {
        Some(kamerton_configuration::LossIdentity::SoftmaxCrossEntropy) => {
            CubeClGraphStage::SoftmaxLogitsGradient
        }
        _ => CubeClGraphStage::MeanSquaredErrorPredictionGradient,
    };
    materialize_matrix(&engine.client, output, stage)
}

pub(crate) enum CubeClDiagnosticGraphReadbackError {
    AuthorityMismatch,
    AllocationFailed,
    Graph(CubeClGraphError),
}

pub(crate) fn materialize_diagnostic_graph(
    engine: &InitializedCubeClEngine,
    result: &CubeClGraphForwardResult,
) -> Result<CubeClDiagnosticGraphReadback, CubeClDiagnosticGraphReadbackError> {
    let state = &result.state;
    if state.parameter_generation_id != *engine.parameter_registry.generation_id()
        || state.validate().is_err()
    {
        return Err(CubeClDiagnosticGraphReadbackError::AuthorityMismatch);
    }
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(state.blocks.len())
        .map_err(|_| CubeClDiagnosticGraphReadbackError::AllocationFailed)?;
    for block in &state.blocks {
        blocks.push(CubeClDiagnosticBlockReadback {
            gated_activation: materialize_matrix(
                &engine.client,
                &block.gated_activation,
                CubeClGraphStage::GatedActivation,
            )?,
            gate_projection: materialize_matrix(
                &engine.client,
                &block.gate_projection,
                CubeClGraphStage::GateProjection,
            )?,
            next_residual_stream: materialize_matrix(
                &engine.client,
                &block.next_residual_stream,
                CubeClGraphStage::NextResidualStream,
            )?,
        });
    }
    Ok(CubeClDiagnosticGraphReadback {
        batch_identity: state.batch_identity.clone(),
        blocks,
        final_activation: materialize_matrix(
            &engine.client,
            &state.final_normalization.normalized,
            CubeClGraphStage::RmsNormalized,
        )?,
    })
}

fn materialize_matrix(
    client: &Client,
    resident: &ResidentTensor,
    stage: CubeClGraphStage,
) -> Result<CubeClDiagnosticMatrixReadback, CubeClDiagnosticGraphReadbackError> {
    let shape = RankTwoHostShape::new(resident.shape(), CubeClGraphTensorRole::ResidualStream)
        .map_err(CubeClDiagnosticGraphReadbackError::Graph)?;
    let values = resident
        .storage_data_type()
        .read_as_binary32(
            client,
            resident.tensor(),
            &[shape.batch_size(), shape.feature_width()],
            stage,
        )
        .map_err(CubeClDiagnosticGraphReadbackError::Graph)?;
    Ok(CubeClDiagnosticMatrixReadback {
        row_count: shape.batch_size(),
        column_count: shape.feature_width(),
        values,
    })
}
