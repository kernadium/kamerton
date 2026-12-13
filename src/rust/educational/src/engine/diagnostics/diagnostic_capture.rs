//! Explicit read-only capture from authenticated native graph owners, never a graph replay.

use crate::configuration::{AdmittedConfiguration, NumericDataType};
use crate::data_type::Tensor;
use crate::kernels::{EducationalExecutionProfile, KernelStorage, OperatorError};
use kamerton_cryptography::Sha256;

use super::super::graph_execution::graph_state::{ForwardState, RetainedForwardState};
use super::super::{
    GraphBackwardResult, GraphForwardResult, InitializedEngine, NativeDiagnosticMatrix,
    NativeDiagnosticSnapshot,
};
use super::reverse_diagnostic::{RetainedReverseDiagnosticSignals, ReverseDiagnosticSignals};

/// Captures existing exact stores without consuming authority or executing arithmetic again.
///
/// With no backward result, the exact forward authority must still be live. With a backward
/// result, its private source allocation must match this exact forward result, even after the
/// one-use authority was consumed. The engine generation and admitted model/workload/profile
/// must still match. Copies remain immutable after their original owner changes or is dropped.
///
/// # Errors
///
/// Refuses mismatched configuration, stale or substituted graph authority, incompatible gradient
/// inventories, nonfinite values, invalid tensor shapes, or incomplete allocation.
pub fn capture_native_diagnostics(
    configuration: &AdmittedConfiguration,
    engine: &InitializedEngine,
    forward: &GraphForwardResult,
    backward: Option<&GraphBackwardResult>,
) -> Result<NativeDiagnosticSnapshot, OperatorError> {
    authenticate(configuration, engine, forward, backward)?;
    let mut snapshot = match &forward.state {
        RetainedForwardState::Binary32(state) => capture_forward(state)?,
        RetainedForwardState::BFloat16(state) => capture_forward(state)?,
    };
    snapshot.configuration = configuration.configuration_sha256().to_owned();
    snapshot.generation = engine.parameter_generation_id().to_owned();
    snapshot.parameters = engine
        .parameter_registry()
        .entries()
        .iter()
        .map(|entry| series(entry.values()))
        .collect::<Result<Vec<_>, _>>()?
        .into_boxed_slice();
    if let Some(backward) = backward {
        snapshot.gradients = backward
            .gradient_registry()
            .entries()
            .iter()
            .map(|entry| series(entry.tensor().values()))
            .collect::<Result<Vec<_>, _>>()?
            .into_boxed_slice();
        if let Some(signals) = &backward.diagnostic_signals {
            match signals {
                RetainedReverseDiagnosticSignals::Binary32(signals) => {
                    capture_reverse(&mut snapshot, signals)?
                }
                RetainedReverseDiagnosticSignals::BFloat16(signals) => {
                    capture_reverse(&mut snapshot, signals)?
                }
            }
        }
    }
    snapshot.identity = identity(&snapshot, forward);
    Ok(snapshot)
}

fn authenticate(
    configuration: &AdmittedConfiguration,
    engine: &InitializedEngine,
    forward: &GraphForwardResult,
    backward: Option<&GraphBackwardResult>,
) -> Result<(), OperatorError> {
    let expected_dtype = match forward.execution_profile() {
        EducationalExecutionProfile::Binary32Diagnostic => NumericDataType::Float32,
        EducationalExecutionProfile::BFloat16Conformance => NumericDataType::Bfloat16,
    };
    if configuration.model_configuration() != &engine.model_configuration()
        || configuration.workload_configuration() != Some(&forward.state.workload())
        || configuration.execution_configuration().compute_data_type() != expected_dtype
    {
        return Err(OperatorError::DimensionMismatch);
    }
    if forward.state.parameter_generation_id() != engine.parameter_generation_id() {
        return Err(OperatorError::StaleOrMissingCache);
    }
    let Some(backward) = backward else {
        return super::super::graph::require_authority(engine, forward, forward.batch_identity())
            .map_err(|_| OperatorError::StaleOrMissingCache);
    };
    let gradients = backward.gradient_registry();
    if !backward
        .source_forward_identity
        .authenticates(&forward.state)
        || gradients.source_parameter_generation_id() != engine.parameter_generation_id()
        || gradients.len() != engine.parameter_registry().len()
    {
        return Err(OperatorError::StaleOrMissingCache);
    }
    require_gradient_inventory(engine, backward)
}

fn require_gradient_inventory(
    engine: &InitializedEngine,
    backward: &GraphBackwardResult,
) -> Result<(), OperatorError> {
    let gradients = backward.gradient_registry();
    for (gradient, parameter) in gradients
        .entries()
        .iter()
        .zip(engine.parameter_registry().entries())
    {
        if gradient.canonical_name() != parameter.canonical_name()
            || gradient.tensor().shape() != parameter.shape()
        {
            return Err(OperatorError::DimensionMismatch);
        }
    }
    Ok(())
}

fn capture_forward<Element: KernelStorage>(
    state: &ForwardState<Element>,
) -> Result<NativeDiagnosticSnapshot, OperatorError> {
    let mut activations = Vec::new();
    let mut gates = Vec::new();
    let mut layers = Vec::new();
    for block in &state.blocks {
        if block.block_number != activations.len() {
            return Err(OperatorError::StaleOrMissingCache);
        }
        activations.push(matrix(&block.gated_activation)?);
        gates.push(matrix(block.gate_projection.result())?);
        layers.push(matrix(&block.next_residual_stream)?);
    }
    layers.push(matrix(state.final_normalization.normalized())?);
    Ok(NativeDiagnosticSnapshot {
        configuration: String::new(),
        generation: String::new(),
        identity: String::new(),
        parameters: Box::new([]),
        gradients: Box::new([]),
        activations: activations.into_boxed_slice(),
        gates: gates.into_boxed_slice(),
        layers: layers.into_boxed_slice(),
        neuron_gradients: Box::new([]),
        layer_gradients: Box::new([]),
        losses: None,
    })
}

fn capture_reverse<Element: KernelStorage>(
    snapshot: &mut NativeDiagnosticSnapshot,
    signals: &ReverseDiagnosticSignals<Element>,
) -> Result<(), OperatorError> {
    if signals.neuron_gradients.len() != snapshot.activations.len()
        || signals.layer_gradients.len() != snapshot.layers.len()
    {
        return Err(OperatorError::DimensionMismatch);
    }
    snapshot.neuron_gradients = signals
        .neuron_gradients
        .iter()
        .map(matrix)
        .collect::<Result<Vec<_>, _>>()?
        .into_boxed_slice();
    snapshot.layer_gradients = signals
        .layer_gradients
        .iter()
        .map(matrix)
        .collect::<Result<Vec<_>, _>>()?
        .into_boxed_slice();
    let rows = snapshot
        .layers
        .first()
        .ok_or(OperatorError::DimensionMismatch)?
        .row_count();
    if signals.per_sample_losses.len() != rows {
        return Err(OperatorError::DimensionMismatch);
    }
    snapshot.losses = Some(series(&signals.per_sample_losses)?);
    for (gradient, activation) in snapshot
        .neuron_gradients
        .iter()
        .zip(&snapshot.activations)
        .chain(snapshot.layer_gradients.iter().zip(&snapshot.layers))
    {
        if gradient.row_count() != activation.row_count()
            || gradient.column_count() != activation.column_count()
        {
            return Err(OperatorError::DimensionMismatch);
        }
    }
    Ok(())
}

fn series<Element: KernelStorage>(values: &[Element]) -> Result<Box<[f64]>, OperatorError> {
    let mut captured = Vec::new();
    captured
        .try_reserve_exact(values.len())
        .map_err(|_| OperatorError::ExtentOverflow)?;
    for value in values {
        captured.push(f64::from(
            value.load().map_err(|_| OperatorError::NonFiniteValue)?,
        ));
    }
    Ok(captured.into_boxed_slice())
}

fn matrix<Element: KernelStorage>(
    tensor: &Tensor<Element>,
) -> Result<NativeDiagnosticMatrix, OperatorError> {
    let [rows, columns] = tensor.shape().dimensions() else {
        return Err(OperatorError::DimensionMismatch);
    };
    Ok(NativeDiagnosticMatrix {
        rows: usize::try_from(*rows).map_err(|_| OperatorError::DimensionMismatch)?,
        columns: usize::try_from(*columns).map_err(|_| OperatorError::DimensionMismatch)?,
        values: series(tensor.values())?,
    })
}

fn identity(snapshot: &NativeDiagnosticSnapshot, forward: &GraphForwardResult) -> String {
    let mut digest = Sha256::new();
    for text in [
        "kamerton.educational.diagnostic-capture/v1",
        &snapshot.configuration,
        &snapshot.generation,
        forward.batch_identity(),
        match forward.execution_profile() {
            EducationalExecutionProfile::Binary32Diagnostic => "fp32",
            EducationalExecutionProfile::BFloat16Conformance => "bf16",
        },
    ] {
        digest.update(&(text.len() as u64).to_le_bytes());
        digest.update(text.as_bytes());
    }
    for group in [&snapshot.parameters, &snapshot.gradients] {
        digest.update(&(group.len() as u64).to_le_bytes());
        for values in group {
            append_values(&mut digest, values.as_ref());
        }
    }
    digest.update(&[u8::from(snapshot.losses.is_some())]);
    if let Some(losses) = &snapshot.losses {
        append_values(&mut digest, losses.as_ref());
    }
    for group in [
        &snapshot.activations,
        &snapshot.gates,
        &snapshot.layers,
        &snapshot.neuron_gradients,
        &snapshot.layer_gradients,
    ] {
        digest.update(&(group.len() as u64).to_le_bytes());
        for matrix in group {
            digest.update(&(matrix.row_count() as u64).to_le_bytes());
            digest.update(&(matrix.column_count() as u64).to_le_bytes());
            append_values(&mut digest, matrix.values());
        }
    }
    digest.finalize_hex()
}

fn append_values(digest: &mut Sha256, values: &[f64]) {
    digest.update(&(values.len() as u64).to_le_bytes());
    for value in values {
        digest.update(&value.to_bits().to_le_bytes());
    }
}
