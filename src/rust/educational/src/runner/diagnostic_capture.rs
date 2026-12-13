//! Runner-owned bridge between engine-owned raw values and diagnostics-owned read-only ports.

use super::EducationalDiagnosticSnapshot;
use crate::configuration::AdmittedConfiguration;
use crate::diagnostics::{DiagnosticError, DiagnosticNumericMatrix, DiagnosticNumericSeries};
use crate::engine::{
    self, GraphBackwardResult, GraphForwardResult, InitializedEngine, NativeDiagnosticMatrix,
};
use crate::kernels::OperatorError;

/// Bridges authenticated native snapshot values without interpreting or recomputing graph math.
///
/// # Errors
/// Refuses the native owner's authority/configuration/shape errors or invalid diagnostic values.
pub fn capture_diagnostics(
    configuration: &AdmittedConfiguration,
    engine: &InitializedEngine,
    forward: &GraphForwardResult,
    backward: Option<&GraphBackwardResult>,
) -> Result<EducationalDiagnosticSnapshot, DiagnosticError> {
    let source = engine::capture_native_diagnostics(configuration, engine, forward, backward)
        .map_err(map_error)?;
    let series = |values: &[Box<[f64]>]| {
        values
            .iter()
            .map(|values| DiagnosticNumericSeries::new(values))
            .collect::<Result<Vec<_>, _>>()
            .map(Vec::into_boxed_slice)
    };
    let matrices = |values: &[NativeDiagnosticMatrix]| {
        values
            .iter()
            .map(|value| {
                DiagnosticNumericMatrix::new(
                    value.row_count(),
                    value.column_count(),
                    value.values(),
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Vec::into_boxed_slice)
    };
    Ok(EducationalDiagnosticSnapshot {
        configuration: source.configuration,
        generation: source.generation,
        identity: source.identity,
        parameters: series(&source.parameters)?,
        gradients: series(&source.gradients)?,
        activations: matrices(&source.activations)?,
        gates: matrices(&source.gates)?,
        layers: matrices(&source.layers)?,
        neuron_gradients: matrices(&source.neuron_gradients)?,
        layer_gradients: matrices(&source.layer_gradients)?,
        losses: source
            .losses
            .as_ref()
            .map(|values| DiagnosticNumericSeries::new(values))
            .transpose()?,
    })
}

fn map_error(error: OperatorError) -> DiagnosticError {
    match error {
        OperatorError::DimensionMismatch => DiagnosticError::EngineConfigurationMismatch,
        OperatorError::StaleOrMissingCache => DiagnosticError::SnapshotBindingMismatch,
        OperatorError::NonFiniteValue => DiagnosticError::InvalidNumericSeries,
        OperatorError::ExtentOverflow => DiagnosticError::AllocationFailed,
        _ => DiagnosticError::SnapshotShapeMismatch("native engine snapshot"),
    }
}
