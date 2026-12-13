//! Focused immutable snapshot fixtures for diagnostic behavior tests.

use std::error::Error;

use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan, configuration_sha256};

use super::{
    DiagnosticLayerSignal, DiagnosticNeuronSignal, DiagnosticNumericMatrix,
    DiagnosticNumericSeries, DiagnosticOptimizerParameterSnapshot,
    ReadOnlyDiagnosticEngineSnapshot, ReadOnlyDiagnosticOptimizerSnapshot,
};

use crate::test_support::TRAINING;
pub(crate) const ENGINE_IDENTITY: &str =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub(crate) const OPTIMIZER_IDENTITY: &str =
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
pub(crate) const GENERATION_IDENTITY: &str =
    "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

pub(crate) fn configuration() -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let mut payload = TRAINING.to_vec();
    for (before, after) in [
        ("\"batch_size\":4", "\"batch_size\":3"),
        ("\"block_count\":3", "\"block_count\":1"),
        ("\"input_width\":64", "\"input_width\":2"),
        ("\"intermediate_width\":170", "\"intermediate_width\":2"),
        ("\"model_width\":64", "\"model_width\":2"),
        ("\"output_width\":64", "\"output_width\":2"),
        (
            "\"optimizer_variant\":\"adamw32\"",
            "\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\"",
        ),
    ] {
        payload = String::from_utf8(payload)?
            .replacen(before, after, 1)
            .into_bytes();
    }
    let digest = configuration_sha256(&payload);
    Ok(AdmittedConfiguration::admit(
        &payload,
        payload.len() as u64,
        &digest,
    )?)
}

pub(crate) struct CompleteEngineSnapshot {
    pub(crate) configuration_sha256: String,
    pub(crate) generation_identity: String,
    pub(crate) snapshot_identity: String,
    parameters: Box<[DiagnosticNumericSeries]>,
    gradients: Box<[DiagnosticNumericSeries]>,
    losses: DiagnosticNumericSeries,
    neuron_activation: DiagnosticNumericMatrix,
    neuron_gradient: DiagnosticNumericMatrix,
    gate_preactivation: DiagnosticNumericMatrix,
    block_activation: DiagnosticNumericMatrix,
    block_gradient: DiagnosticNumericMatrix,
    final_activation: DiagnosticNumericMatrix,
    final_gradient: DiagnosticNumericMatrix,
}

impl CompleteEngineSnapshot {
    pub(crate) fn new(configuration: &AdmittedConfiguration) -> Result<Self, Box<dyn Error>> {
        let plan = ParameterShapePlan::new(configuration.model_configuration());
        let mut parameters = zero_series(&plan)?;
        parameters[0] = sparse(&plan, 0, &[(0, 3.0), (1, -4.0)])?;
        parameters[2] = sparse(&plan, 2, &[(0, 3.0), (1, 4.0)])?;
        parameters[4] = sparse(&plan, 4, &[(0, 3.0), (2, 4.0)])?;
        parameters[6] = sparse(&plan, 6, &[(0, 1.0), (1, 2.0)])?;
        let mut gradients = zero_series(&plan)?;
        gradients[0] = sparse(&plan, 0, &[(0, 1.0), (1, -3.0)])?;
        gradients[2] = sparse(&plan, 2, &[(0, 1.0)])?;
        gradients[6] = sparse(&plan, 6, &[(0, 1.0)])?;
        Ok(Self {
            configuration_sha256: configuration.configuration_sha256().to_owned(),
            generation_identity: GENERATION_IDENTITY.to_owned(),
            snapshot_identity: ENGINE_IDENTITY.to_owned(),
            parameters: parameters.into_boxed_slice(),
            gradients: gradients.into_boxed_slice(),
            losses: series(&[1.0, 2.0, 4.0])?,
            neuron_activation: matrix(&[1.0, 0.0, 0.0, 0.0, 3.0, 0.0])?,
            neuron_gradient: matrix(&[2.0, 1.0, -2.0, 0.0, 1.0, -1.0])?,
            gate_preactivation: matrix(&[10.0, -10.0, 10.0, -10.0, 10.0, -10.0])?,
            block_activation: matrix(&[3.0, 4.0, 0.0, 0.0, 0.0, 0.0])?,
            block_gradient: matrix(&[0.0, 0.0, 6.0, 8.0, 0.0, 0.0])?,
            final_activation: matrix(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0])?,
            final_gradient: matrix(&[2.0, 2.0, 2.0, 2.0, 2.0, 2.0])?,
        })
    }
}

impl ReadOnlyDiagnosticEngineSnapshot for CompleteEngineSnapshot {
    fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    fn parameter_generation_id(&self) -> &str {
        &self.generation_identity
    }

    fn snapshot_identity_sha256(&self) -> &str {
        &self.snapshot_identity
    }

    fn parameter_gradient(&self, parameter_index: usize) -> Option<&DiagnosticNumericSeries> {
        self.gradients.get(parameter_index)
    }

    fn per_sample_losses(&self) -> Option<&DiagnosticNumericSeries> {
        Some(&self.losses)
    }

    fn layer_signal(
        &self,
        layer_ordinal: usize,
        signal: DiagnosticLayerSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        match (layer_ordinal, signal) {
            (0, DiagnosticLayerSignal::Activation) => Some(&self.block_activation),
            (0, DiagnosticLayerSignal::ActivationGradient) => Some(&self.block_gradient),
            (1, DiagnosticLayerSignal::Activation) => Some(&self.final_activation),
            (1, DiagnosticLayerSignal::ActivationGradient) => Some(&self.final_gradient),
            _ => None,
        }
    }

    fn neuron_signal(
        &self,
        block_number: usize,
        signal: DiagnosticNeuronSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        if block_number != 0 {
            return None;
        }
        match signal {
            DiagnosticNeuronSignal::Activation => Some(&self.neuron_activation),
            DiagnosticNeuronSignal::Gradient => Some(&self.neuron_gradient),
            DiagnosticNeuronSignal::GatePreactivation => Some(&self.gate_preactivation),
        }
    }

    fn parameter(&self, parameter_index: usize) -> Option<&DiagnosticNumericSeries> {
        self.parameters.get(parameter_index)
    }
}

pub(crate) struct CompleteOptimizerSnapshot {
    configuration_sha256: String,
    pub(crate) generation_identity: String,
    states: Box<[DiagnosticOptimizerParameterSnapshot]>,
    codebook: DiagnosticNumericSeries,
}

impl CompleteOptimizerSnapshot {
    pub(crate) fn new(configuration: &AdmittedConfiguration) -> Result<Self, Box<dyn Error>> {
        let plan = ParameterShapePlan::new(configuration.model_configuration());
        let mut first_moments = zero_series(&plan)?;
        let mut second_moments = zero_series(&plan)?;
        first_moments[0] = sparse(&plan, 0, &[(0, 1.0), (1, 2.0), (2, 2.0)])?;
        second_moments[0] = sparse(&plan, 0, &[(0, 4.0)])?;
        let mut states = Vec::new();
        for parameter_index in 0..plan.parameter_count() as usize {
            let element_count = first_moments[parameter_index].len();
            let products = DiagnosticNumericSeries::new(&vec![1.0; element_count])?;
            states.push(DiagnosticOptimizerParameterSnapshot::new(
                first_moments[parameter_index].clone(),
                second_moments[parameter_index].clone(),
                products.clone(),
                products,
                parameter_index == 0,
            )?);
        }
        Ok(Self {
            configuration_sha256: configuration.configuration_sha256().to_owned(),
            generation_identity: GENERATION_IDENTITY.to_owned(),
            states: states.into_boxed_slice(),
            codebook: DiagnosticNumericSeries::new(&vec![0.0; 256])?,
        })
    }
}

impl ReadOnlyDiagnosticOptimizerSnapshot for CompleteOptimizerSnapshot {
    fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    fn optimizer_variant_id(&self) -> &str {
        "hybrid_blockwise_adamw8bit"
    }

    fn parameter_generation_id(&self) -> &str {
        &self.generation_identity
    }

    fn snapshot_identity_sha256(&self) -> &str {
        OPTIMIZER_IDENTITY
    }

    fn first_moment_codebook(&self) -> Option<&DiagnosticNumericSeries> {
        Some(&self.codebook)
    }

    fn parameter_state(
        &self,
        parameter_index: usize,
    ) -> Option<&DiagnosticOptimizerParameterSnapshot> {
        self.states.get(parameter_index)
    }
}

fn zero_series(plan: &ParameterShapePlan) -> Result<Vec<DiagnosticNumericSeries>, Box<dyn Error>> {
    let mut values = Vec::new();
    for parameter_index in 0..plan.parameter_count() {
        let count = usize::try_from(plan.descriptor(parameter_index)?.shape().element_count())?;
        values.push(DiagnosticNumericSeries::new(&vec![0.0; count])?);
    }
    Ok(values)
}

fn sparse(
    plan: &ParameterShapePlan,
    parameter_index: u64,
    nonzero: &[(usize, f64)],
) -> Result<DiagnosticNumericSeries, Box<dyn Error>> {
    let count = usize::try_from(plan.descriptor(parameter_index)?.shape().element_count())?;
    let mut values = vec![0.0; count];
    for (index, value) in nonzero {
        values[*index] = *value;
    }
    Ok(DiagnosticNumericSeries::new(&values)?)
}

fn series(values: &[f64]) -> Result<DiagnosticNumericSeries, Box<dyn Error>> {
    Ok(DiagnosticNumericSeries::new(values)?)
}

fn matrix(values: &[f64]) -> Result<DiagnosticNumericMatrix, Box<dyn Error>> {
    Ok(DiagnosticNumericMatrix::new(3, 2, values)?)
}
