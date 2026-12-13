//! Engine-owned immutable evidence adapter; absent reverse signals remain absent.

use crate::diagnostics::{
    DiagnosticLayerSignal, DiagnosticNeuronSignal, DiagnosticNumericMatrix,
    DiagnosticNumericSeries, ReadOnlyDiagnosticEngineSnapshot,
};

/// Immutable copies of actual forward stores, parameters, and optional matching gradients.
///
/// Intermediate reverse signals and per-sample losses exist only when explicitly selected.
/// This partial capture does not implement the pending public inspection wire projection.
#[derive(Clone, Debug)]
pub struct EducationalDiagnosticSnapshot {
    pub(crate) configuration: String,
    pub(crate) generation: String,
    pub(crate) identity: String,
    pub(crate) parameters: Box<[DiagnosticNumericSeries]>,
    pub(crate) gradients: Box<[DiagnosticNumericSeries]>,
    pub(crate) activations: Box<[DiagnosticNumericMatrix]>,
    pub(crate) gates: Box<[DiagnosticNumericMatrix]>,
    pub(crate) layers: Box<[DiagnosticNumericMatrix]>,
    pub(crate) neuron_gradients: Box<[DiagnosticNumericMatrix]>,
    pub(crate) layer_gradients: Box<[DiagnosticNumericMatrix]>,
    pub(crate) losses: Option<DiagnosticNumericSeries>,
}

impl ReadOnlyDiagnosticEngineSnapshot for EducationalDiagnosticSnapshot {
    fn configuration_sha256(&self) -> &str {
        &self.configuration
    }

    fn parameter_generation_id(&self) -> &str {
        &self.generation
    }

    fn snapshot_identity_sha256(&self) -> &str {
        &self.identity
    }

    fn parameter_gradient(&self, parameter_index: usize) -> Option<&DiagnosticNumericSeries> {
        self.gradients.get(parameter_index)
    }

    fn per_sample_losses(&self) -> Option<&DiagnosticNumericSeries> {
        self.losses.as_ref()
    }

    fn layer_signal(
        &self,
        layer_ordinal: usize,
        signal: DiagnosticLayerSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        match signal {
            DiagnosticLayerSignal::Activation => self.layers.get(layer_ordinal),
            DiagnosticLayerSignal::ActivationGradient => self.layer_gradients.get(layer_ordinal),
        }
    }

    fn neuron_signal(
        &self,
        block_number: usize,
        signal: DiagnosticNeuronSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        match signal {
            DiagnosticNeuronSignal::Activation => self.activations.get(block_number),
            DiagnosticNeuronSignal::GatePreactivation => self.gates.get(block_number),
            DiagnosticNeuronSignal::Gradient => self.neuron_gradients.get(block_number),
        }
    }

    fn parameter(&self, parameter_index: usize) -> Option<&DiagnosticNumericSeries> {
        self.parameters.get(parameter_index)
    }
}
