//! Output-only graph execution with no retained backward authority or intermediates.

use super::graph_execution::graph_forward::view;
use super::{GraphExecutionError, GraphOutputView, GraphTarget, InitializedEngine};
use crate::configuration::WorkloadConfiguration;
use crate::data_type::{BFloat16, Tensor, TensorView};
use crate::kernels::{EducationalExecutionProfile, KernelStorage, OperatorError};

mod resident;
pub use resident::{ResidentPredictionInput, ResidentPredictionOwner};

enum PredictionStorage {
    Binary32(Tensor<f32>),
    BFloat16(Tensor<BFloat16>),
}

/// One owned prediction and optional scalar loss, with no hidden backward/cache authority.
pub struct GraphPrediction {
    output: PredictionStorage,
    loss: Option<Tensor<f32>>,
}

impl GraphPrediction {
    /// Borrows the output in its exact configured storage representation.
    ///
    /// # Errors
    ///
    /// Returns a typed view refusal if owned output storage cannot be re-admitted.
    pub fn output(&self) -> Result<GraphOutputView<'_>, GraphExecutionError> {
        match &self.output {
            PredictionStorage::Binary32(tensor) => Ok(GraphOutputView::Binary32(view(tensor)?)),
            PredictionStorage::BFloat16(tensor) => Ok(GraphOutputView::BFloat16(view(tensor)?)),
        }
    }

    /// Borrows the optional rank-zero FP32 loss without retaining its reverse intermediates.
    #[must_use]
    pub const fn loss(&self) -> Option<&Tensor<f32>> {
        self.loss.as_ref()
    }
}

/// Executes the existing graph arithmetic without retaining backward intermediates.
///
/// Existing engine cache authority, if any, is neither consumed nor replaced. Supplying a target
/// computes the configured loss from this prediction only; it never executes backward.
///
/// # Errors
///
/// Returns an input, target, profile, extent or nonfinite refusal without a partial result.
pub fn predict(
    engine: &InitializedEngine,
    workload: WorkloadConfiguration,
    input: &TensorView<'_, f32>,
    target: Option<&GraphTarget<'_>>,
    profile: EducationalExecutionProfile,
) -> Result<GraphPrediction, GraphExecutionError> {
    if let Some(target) = target {
        super::graph_execution::graph_loss::validate_target(
            engine.model_configuration,
            workload,
            target,
        )?;
    }
    match profile {
        EducationalExecutionProfile::Binary32Diagnostic => {
            let (output, loss) = evaluate::<f32>(engine, workload, input, target, profile)?;
            Ok(GraphPrediction {
                output: PredictionStorage::Binary32(output),
                loss,
            })
        }
        EducationalExecutionProfile::BFloat16Conformance => {
            let (output, loss) = evaluate::<BFloat16>(engine, workload, input, target, profile)?;
            Ok(GraphPrediction {
                output: PredictionStorage::BFloat16(output),
                loss,
            })
        }
    }
}

fn evaluate<Element: KernelStorage>(
    engine: &InitializedEngine,
    workload: WorkloadConfiguration,
    input: &TensorView<'_, f32>,
    target: Option<&GraphTarget<'_>>,
    profile: EducationalExecutionProfile,
) -> Result<(Tensor<Element>, Option<Tensor<f32>>), OperatorError> {
    let output = super::graph_execution::graph_forward::predict::<Element>(
        engine.model_configuration,
        workload,
        &engine.parameter_registry,
        input,
        profile,
    )?;
    let loss = target
        .map(|target| {
            super::graph_execution::graph_loss::loss_forward(&view(&output)?, target, profile)
        })
        .transpose()?;
    Ok((output, loss))
}
