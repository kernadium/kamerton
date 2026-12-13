//! rust_cubecl engine snapshot capture over explicit parameter and retained-activation readback.
use kamerton_configuration::ParameterShapePlan;
use kamerton_diagnostics::{
    DiagnosticLayerSignal, DiagnosticNeuronSignal, DiagnosticNumericMatrix,
    DiagnosticNumericSeries, DiagnosticSnapshotIdentity as SnapshotIdentity,
    ReadOnlyDiagnosticEngineSnapshot,
};

use super::CubeClDiagnosticCaptureError;
use crate::engine::{
    CubeClDiagnosticGraphReadback, CubeClDiagnosticGraphReadbackError,
    CubeClDiagnosticMatrixReadback, CubeClGraphBackwardResult, CubeClGraphForwardResult,
    materialize_diagnostic_graph, materialize_diagnostic_parameters,
};
use crate::runner::CubeClTrainingState;
mod reverse;

struct NeuronSignals {
    activation: DiagnosticNumericMatrix,
    gradient: Option<DiagnosticNumericMatrix>,
    gate_preactivation: DiagnosticNumericMatrix,
}

struct LayerSignals {
    activation: DiagnosticNumericMatrix,
    gradient: Option<DiagnosticNumericMatrix>,
}

struct CapturedGraphSignals {
    batch_identity: Option<String>,
    neurons: Vec<NeuronSignals>,
    layers: Vec<LayerSignals>,
}

pub(super) struct CubeClDiagnosticEngineSnapshot {
    configuration_sha256: String,
    parameter_generation_id: String,
    snapshot_identity_sha256: String,
    parameters: Box<[DiagnosticNumericSeries]>,
    parameter_gradients: Box<[Option<DiagnosticNumericSeries>]>,
    per_sample_losses: Option<DiagnosticNumericSeries>,
    neuron_signals: Box<[NeuronSignals]>,
    layer_signals: Box<[LayerSignals]>,
}

pub(super) fn capture(
    state: &CubeClTrainingState,
    forward: Option<&CubeClGraphForwardResult>,
    backward: Option<&CubeClGraphBackwardResult>,
) -> Result<CubeClDiagnosticEngineSnapshot, CubeClDiagnosticCaptureError> {
    if state.engine().model_configuration() != *state.configuration().model_configuration() {
        return Err(CubeClDiagnosticCaptureError::ConfigurationMismatch);
    }
    authenticate_runtime_evidence(state, forward, backward)?;
    let plan = ParameterShapePlan::new(state.configuration().model_configuration());
    let raw_parameters = materialize_diagnostic_parameters(state.engine())?;
    let expected_count = usize::try_from(plan.parameter_count())
        .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
    if raw_parameters.len() != expected_count {
        return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
    }
    let parameters = capture_parameters(raw_parameters)?;
    let parameter_gradients = capture_gradients(&plan, state, backward)?;
    let mut graph = match forward {
        Some(result) => capture_graph(state, result)?,
        None if backward.is_none() => CapturedGraphSignals {
            batch_identity: None,
            neurons: Vec::new(),
            layers: Vec::new(),
        },
        None => return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch),
    };
    let per_sample_losses = reverse::capture(state, forward, backward, &mut graph)?;
    let configuration_sha256 = state.configuration().configuration_sha256().to_owned();
    let parameter_generation_id = state.engine().parameter_generation_id().as_str().to_owned();
    let snapshot_identity_sha256 = snapshot_identity(&EngineSnapshotIdentityInput {
        configuration_sha256: &configuration_sha256,
        parameter_generation_id: &parameter_generation_id,
        batch_identity: graph.batch_identity.as_deref(),
        parameters: &parameters,
        gradients: &parameter_gradients,
        per_sample_losses: per_sample_losses.as_ref(),
        neurons: &graph.neurons,
        layers: &graph.layers,
    });
    Ok(CubeClDiagnosticEngineSnapshot {
        configuration_sha256,
        parameter_generation_id,
        snapshot_identity_sha256,
        parameters: parameters.into_boxed_slice(),
        parameter_gradients: parameter_gradients.into_boxed_slice(),
        per_sample_losses,
        neuron_signals: graph.neurons.into_boxed_slice(),
        layer_signals: graph.layers.into_boxed_slice(),
    })
}

fn authenticate_runtime_evidence(
    state: &CubeClTrainingState,
    forward: Option<&CubeClGraphForwardResult>,
    backward: Option<&CubeClGraphBackwardResult>,
) -> Result<(), CubeClDiagnosticCaptureError> {
    let live_generation = state.engine().parameter_generation_id().as_str();
    let authentic = match (forward, backward) {
        (None, None) => true,
        (Some(forward), None) => forward.parameter_generation_id() == live_generation,
        (Some(forward), Some(backward)) => {
            forward.parameter_generation_id() == live_generation
                && backward
                    .gradient_registry()
                    .source_parameter_generation_id()
                    == live_generation
                && backward.matches_forward(forward)
        }
        (None, Some(_)) => false,
    };
    if authentic {
        Ok(())
    } else {
        Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)
    }
}

fn capture_parameters(
    raw_parameters: Vec<Vec<f32>>,
) -> Result<Vec<DiagnosticNumericSeries>, CubeClDiagnosticCaptureError> {
    let mut parameters = Vec::new();
    parameters
        .try_reserve_exact(raw_parameters.len())
        .map_err(|_| CubeClDiagnosticCaptureError::AllocationFailed)?;
    for values in raw_parameters {
        parameters.push(series(&values)?);
    }
    Ok(parameters)
}

fn capture_gradients(
    plan: &ParameterShapePlan,
    state: &CubeClTrainingState,
    backward: Option<&CubeClGraphBackwardResult>,
) -> Result<Vec<Option<DiagnosticNumericSeries>>, CubeClDiagnosticCaptureError> {
    let expected = usize::try_from(plan.parameter_count())
        .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
    let mut gradients = Vec::new();
    gradients
        .try_reserve_exact(expected)
        .map_err(|_| CubeClDiagnosticCaptureError::AllocationFailed)?;
    let Some(result) = backward else {
        gradients.resize_with(expected, || None);
        return Ok(gradients);
    };
    let registry = result.gradient_registry();
    if registry.source_parameter_generation_id()
        != state.engine().parameter_generation_id().as_str()
        || registry.len() != expected
    {
        return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
    }
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let entry = registry
            .entries()
            .get(
                usize::try_from(index)
                    .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?,
            )
            .ok_or(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
        if entry.canonical_name() != descriptor.canonical_name()
            || entry.shape() != descriptor.shape()
        {
            return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
        }
        gradients.push(Some(series(entry.values())?));
    }
    Ok(gradients)
}

fn capture_graph(
    state: &CubeClTrainingState,
    result: &CubeClGraphForwardResult,
) -> Result<CapturedGraphSignals, CubeClDiagnosticCaptureError> {
    let readback =
        materialize_diagnostic_graph(state.engine(), result).map_err(|error| match error {
            CubeClDiagnosticGraphReadbackError::AuthorityMismatch => {
                CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch
            }
            CubeClDiagnosticGraphReadbackError::AllocationFailed => {
                CubeClDiagnosticCaptureError::AllocationFailed
            }
            CubeClDiagnosticGraphReadbackError::Graph(error) => {
                CubeClDiagnosticCaptureError::Graph(error)
            }
        })?;
    let expected_blocks =
        usize::try_from(state.configuration().model_configuration().block_count())
            .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
    if readback.blocks.len() != expected_blocks {
        return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
    }
    graph_signals(readback)
}

fn graph_signals(
    readback: CubeClDiagnosticGraphReadback,
) -> Result<CapturedGraphSignals, CubeClDiagnosticCaptureError> {
    let mut neurons = Vec::new();
    let mut layers = Vec::new();
    neurons
        .try_reserve_exact(readback.blocks.len())
        .map_err(|_| CubeClDiagnosticCaptureError::AllocationFailed)?;
    layers
        .try_reserve_exact(readback.blocks.len() + 1)
        .map_err(|_| CubeClDiagnosticCaptureError::AllocationFailed)?;
    for block in readback.blocks {
        neurons.push(NeuronSignals {
            activation: matrix(block.gated_activation)?,
            gradient: None,
            gate_preactivation: matrix(block.gate_projection)?,
        });
        layers.push(LayerSignals {
            activation: matrix(block.next_residual_stream)?,
            gradient: None,
        });
    }
    layers.push(LayerSignals {
        activation: matrix(readback.final_activation)?,
        gradient: None,
    });
    Ok(CapturedGraphSignals {
        batch_identity: Some(readback.batch_identity),
        neurons,
        layers,
    })
}

fn matrix(
    readback: CubeClDiagnosticMatrixReadback,
) -> Result<DiagnosticNumericMatrix, CubeClDiagnosticCaptureError> {
    let values = binary64_values(&readback.values)?;
    Ok(DiagnosticNumericMatrix::new(
        readback.row_count,
        readback.column_count,
        &values,
    )?)
}

fn series(values: &[f32]) -> Result<DiagnosticNumericSeries, CubeClDiagnosticCaptureError> {
    Ok(DiagnosticNumericSeries::new(&binary64_values(values)?)?)
}

fn binary64_values(values: &[f32]) -> Result<Vec<f64>, CubeClDiagnosticCaptureError> {
    let mut converted = Vec::new();
    converted
        .try_reserve_exact(values.len())
        .map_err(|_| CubeClDiagnosticCaptureError::AllocationFailed)?;
    converted.extend(values.iter().map(|value| f64::from(*value)));
    Ok(converted)
}

impl ReadOnlyDiagnosticEngineSnapshot for CubeClDiagnosticEngineSnapshot {
    fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }

    fn snapshot_identity_sha256(&self) -> &str {
        &self.snapshot_identity_sha256
    }

    fn parameter_gradient(&self, parameter_index: usize) -> Option<&DiagnosticNumericSeries> {
        self.parameter_gradients.get(parameter_index)?.as_ref()
    }

    fn per_sample_losses(&self) -> Option<&DiagnosticNumericSeries> {
        self.per_sample_losses.as_ref()
    }

    fn layer_signal(
        &self,
        layer_ordinal: usize,
        signal: DiagnosticLayerSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        let layer = self.layer_signals.get(layer_ordinal)?;
        match signal {
            DiagnosticLayerSignal::Activation => Some(&layer.activation),
            DiagnosticLayerSignal::ActivationGradient => layer.gradient.as_ref(),
        }
    }

    fn neuron_signal(
        &self,
        block_number: usize,
        signal: DiagnosticNeuronSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        let block = self.neuron_signals.get(block_number)?;
        match signal {
            DiagnosticNeuronSignal::Activation => Some(&block.activation),
            DiagnosticNeuronSignal::Gradient => block.gradient.as_ref(),
            DiagnosticNeuronSignal::GatePreactivation => Some(&block.gate_preactivation),
        }
    }

    fn parameter(&self, parameter_index: usize) -> Option<&DiagnosticNumericSeries> {
        self.parameters.get(parameter_index)
    }
}

struct EngineSnapshotIdentityInput<'snapshot> {
    configuration_sha256: &'snapshot str,
    parameter_generation_id: &'snapshot str,
    batch_identity: Option<&'snapshot str>,
    parameters: &'snapshot [DiagnosticNumericSeries],
    gradients: &'snapshot [Option<DiagnosticNumericSeries>],
    per_sample_losses: Option<&'snapshot DiagnosticNumericSeries>,
    neurons: &'snapshot [NeuronSignals],
    layers: &'snapshot [LayerSignals],
}

fn snapshot_identity(input: &EngineSnapshotIdentityInput<'_>) -> String {
    let mut identity = SnapshotIdentity::new(
        "kamerton.cubecl-diagnostic-engine-snapshot/v1",
        input.configuration_sha256,
        input.parameter_generation_id,
    );
    identity.append_text(input.batch_identity.unwrap_or("no_runtime_batch"));
    for (index, parameter) in input.parameters.iter().enumerate() {
        identity.append_series(&format!("parameter:{index}"), parameter);
        if let Some(gradient) = &input.gradients[index] {
            identity.append_series(&format!("parameter_gradient:{index}"), gradient);
        }
    }
    if let Some(losses) = input.per_sample_losses {
        identity.append_series("per_sample_losses", losses);
    }
    for (index, block) in input.neurons.iter().enumerate() {
        identity.append_matrix(
            &format!("neuron:{index}:activation"),
            None,
            &block.activation,
        );
        if let Some(gradient) = &block.gradient {
            identity.append_matrix(&format!("neuron:{index}:gradient"), None, gradient);
        }
        identity.append_matrix(
            &format!("neuron:{index}:gate_preactivation"),
            None,
            &block.gate_preactivation,
        );
    }
    for (index, layer) in input.layers.iter().enumerate() {
        identity.append_matrix(
            &format!("layer:{index}:activation"),
            None,
            &layer.activation,
        );
        if let Some(gradient) = &layer.gradient {
            identity.append_matrix(
                &format!("layer:{index}:activation_gradient"),
                None,
                gradient,
            );
        }
    }
    identity.finish()
}
