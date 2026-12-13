//! Bind authenticated production reverse values into the immutable diagnostic projection.

use super::{CapturedGraphSignals, CubeClDiagnosticCaptureError, matrix, series};
use crate::engine::{
    CubeClDiagnosticGraphReadbackError, CubeClGraphBackwardResult, CubeClGraphForwardResult,
    materialize_diagnostic_reverse,
};
use crate::runner::CubeClTrainingState;
use kamerton_diagnostics::{DiagnosticNumericMatrix, DiagnosticNumericSeries};

pub(super) fn capture(
    state: &CubeClTrainingState,
    forward: Option<&CubeClGraphForwardResult>,
    backward: Option<&CubeClGraphBackwardResult>,
    graph: &mut CapturedGraphSignals,
) -> Result<Option<DiagnosticNumericSeries>, CubeClDiagnosticCaptureError> {
    let (Some(forward), Some(backward)) = (forward, backward) else {
        return Ok(None);
    };
    let Some(readback) =
        materialize_diagnostic_reverse(state.engine(), forward, backward).map_err(capture_error)?
    else {
        return Ok(None);
    };
    // Output/logits evidence is distinct from the paired final normalization gradient.
    let output = &readback.output_gradient;
    if output.row_count as u64 != forward.output_shape().dimensions()[0]
        || output.column_count as u64 != forward.output_shape().dimensions()[1]
    {
        return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
    }
    if graph.neurons.len() != readback.neurons.len() || graph.layers.len() != readback.layers.len()
    {
        return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
    }
    for (signal, gradient) in graph.neurons.iter_mut().zip(readback.neurons) {
        require_shape(&signal.activation, &gradient)?;
        signal.gradient = Some(matrix(gradient)?);
    }
    for (signal, gradient) in graph.layers.iter_mut().zip(readback.layers) {
        require_shape(&signal.activation, &gradient)?;
        signal.gradient = Some(matrix(gradient)?);
    }
    Ok(Some(series(&readback.per_sample_losses)?))
}

fn capture_error(error: CubeClDiagnosticGraphReadbackError) -> CubeClDiagnosticCaptureError {
    match error {
        CubeClDiagnosticGraphReadbackError::AuthorityMismatch => {
            CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch
        }
        CubeClDiagnosticGraphReadbackError::AllocationFailed => {
            CubeClDiagnosticCaptureError::AllocationFailed
        }
        CubeClDiagnosticGraphReadbackError::Graph(error) => {
            CubeClDiagnosticCaptureError::Graph(error)
        }
    }
}

fn require_shape(
    activation: &DiagnosticNumericMatrix,
    gradient: &crate::engine::CubeClDiagnosticMatrixReadback,
) -> Result<(), CubeClDiagnosticCaptureError> {
    if gradient.row_count == activation.row_count()
        && gradient.column_count == activation.column_count()
    {
        Ok(())
    } else {
        Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)
    }
}
