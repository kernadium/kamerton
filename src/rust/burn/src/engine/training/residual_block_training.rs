//! Test-only first-block bfloat16 training witness over the selected Burn backend.

use crate::BurnGraphTensorRole;
use crate::host_boundary::{require_count, validate_host_values};

use super::InitializedBurnEngine;
use super::projection_training::graph::{projection_dimensions, validate_residual_stream};

#[path = "residual_block_training/boundary.rs"]
mod boundary;
#[path = "residual_block_training/error.rs"]
mod error;
#[path = "residual_block_training/graph.rs"]
mod graph;
#[path = "residual_block_training/result.rs"]
mod result;

pub use error::BurnResidualBlockTrainingError;
pub use result::BurnResidualBlockTrainingResult;

/// Executes one complete first residual block forward and reverse on the selected Burn tape.
///
/// The graph stores residuals, normalized activations, up/gate projections, gated
/// activation, down projection, next residual, and activation gradients in bfloat16. RMS
/// statistics, immutable parameter masters, and parameter gradients stay fp32. The combined
/// SwiGLU backward evaluates `upstream * up * SiLU'(gate)` in fp32 and rounds only its final gate
/// gradient. Forward SiLU and multiplication stay wide until the single gated-activation store.
///
/// No intermediate is read or synchronized. Only the next residual and five final gradients cross
/// one terminal transaction. Contractions use the selected output-typed Burn library route,
/// without claiming native instruction use. This developer witness makes no
/// whole-model, optimizer, numerical-conformance, runner, or
/// artifact-publication claim.
///
/// # Errors
///
/// Returns a typed route, dtype, generation, parameter, shape, input, gradient, or terminal-boundary
/// refusal without publishing a partial result.
pub fn execute_first_residual_block_bf16_training_unregistered(
    engine: &InitializedBurnEngine,
    residual_stream: &[f32],
    result_gradient: &[f32],
) -> Result<BurnResidualBlockTrainingResult, BurnResidualBlockTrainingError> {
    let dimensions = projection_dimensions(engine)?;
    validate_residual_stream(residual_stream, dimensions.residual_count)?;
    require_count(
        BurnGraphTensorRole::ResultGradient,
        dimensions.residual_count,
        result_gradient.len(),
    )?;
    validate_host_values(BurnGraphTensorRole::ResultGradient, result_gradient)?;
    let outputs = graph::execute(engine, residual_stream, result_gradient, &dimensions)?;
    boundary::read(engine, dimensions, outputs)
}
