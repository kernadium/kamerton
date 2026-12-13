//! Read-only ordinary inspection of authenticated checkpoint bytes; no runtime or graph executes.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_cryptography::Sha256;
use kamerton_diagnostics::{
    DiagnosticError, DiagnosticLayerSignal, DiagnosticNeuronSignal, DiagnosticNumericMatrix,
    DiagnosticNumericSeries, ReadOnlyDiagnosticEngineSnapshot,
};

use super::CubeClDiagnosticCaptureError;
use crate::engine::{HostParameter, decode_parameter_tensorpack, fingerprint};

fn series_from_host(
    host: Vec<HostParameter>,
) -> Result<Vec<DiagnosticNumericSeries>, DiagnosticError> {
    host.into_iter()
        .map(|parameter| {
            let values = parameter
                .into_parts()
                .1
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<_>>();
            DiagnosticNumericSeries::new(&values)
        })
        .collect()
}

pub(crate) struct OrdinaryEngineSnapshot {
    configuration: String,
    generation: String,
    identity: String,
    parameters: Vec<DiagnosticNumericSeries>,
    gradients: Option<Vec<DiagnosticNumericSeries>>,
    parameter_sha256: String,
    fingerprint: String,
    authority_generation: Option<String>,
    graph: Option<OrdinaryGraphSignals>,
    backward: Option<OrdinaryBackwardSignals>,
    evidence_hashes: std::collections::BTreeMap<&'static str, String>,
}

pub(crate) struct OrdinaryGraphSignals {
    pub(crate) neurons: Vec<(DiagnosticNumericMatrix, DiagnosticNumericMatrix)>,
    pub(crate) layers: Vec<DiagnosticNumericMatrix>,
    pub(crate) batch: String,
}

pub(crate) struct OrdinaryBackwardSignals {
    pub(crate) neurons: Option<Vec<DiagnosticNumericMatrix>>,
    pub(crate) layers: Option<Vec<DiagnosticNumericMatrix>>,
    pub(crate) output: Option<DiagnosticNumericMatrix>,
    pub(crate) losses: Option<DiagnosticNumericSeries>,
    pub(crate) batch: String,
    /// A producer statement only, unless independently joined to an actual cache.
    pub(crate) cache_digest: String,
    pub(crate) block_count: usize,
}

impl OrdinaryEngineSnapshot {
    pub(crate) fn has_snapshot_authority(&self) -> bool {
        self.authority_generation.is_some()
    }
    pub(crate) fn capture(
        configuration: &AdmittedConfiguration,
        artifact: (&[u8], u64, &str),
    ) -> Result<Self, CubeClDiagnosticCaptureError> {
        let host = decode_parameter_tensorpack(configuration.model_configuration(), artifact)?;
        let generation = fingerprint(&host).as_str().to_owned();
        let mut identity = Sha256::new();
        identity.update(b"kamerton:rust_cubecl:ordinary-inspection:1\0");
        identity.update(configuration.configuration_sha256().as_bytes());
        identity.update(generation.as_bytes());
        identity.update(artifact.2.as_bytes());
        let parameters = series_from_host(host)?;
        Ok(Self {
            configuration: configuration.configuration_sha256().to_owned(),
            generation: generation.clone(),
            identity: identity.finalize_hex(),
            parameters,
            gradients: None,
            parameter_sha256: artifact.2.to_owned(),
            fingerprint: generation,
            authority_generation: None,
            graph: None,
            backward: None,
            evidence_hashes: std::collections::BTreeMap::new(),
        })
    }

    pub(crate) fn adopt_gradients(
        &mut self,
        configuration: &AdmittedConfiguration,
        artifact: (&[u8], u64, &str),
        generation: &str,
        fingerprint: &str,
    ) -> Result<(), CubeClDiagnosticCaptureError> {
        if self.fingerprint != fingerprint
            || self
                .authority_generation
                .as_deref()
                .is_some_and(|prior| prior != generation)
        {
            return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
        }
        let host = decode_parameter_tensorpack(configuration.model_configuration(), artifact)?;
        let gradients = series_from_host(host)?;
        self.authority_generation = Some(generation.to_owned());
        self.evidence_hashes
            .insert("gradient_snapshot", artifact.2.to_owned());
        self.gradients = Some(gradients);
        self.generation = generation.to_owned();
        self.rehash();
        Ok(())
    }

    pub(crate) fn adopt_graph(
        &mut self,
        graph: OrdinaryGraphSignals,
        digest: &str,
        generation: &str,
        fingerprint: &str,
    ) -> Result<(), CubeClDiagnosticCaptureError> {
        if self.fingerprint != fingerprint
            || self
                .authority_generation
                .as_deref()
                .is_some_and(|prior| prior != generation)
        {
            return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
        }
        if self.backward.as_ref().is_some_and(|backward| {
            backward.batch != graph.batch || backward.cache_digest != digest
        }) {
            return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
        }
        self.authority_generation = Some(generation.to_owned());
        self.evidence_hashes
            .insert("activation_cache", digest.to_owned());
        self.graph = Some(graph);
        self.generation = generation.to_owned();
        self.rehash();
        Ok(())
    }

    pub(crate) fn adopt_backward(
        &mut self,
        signals: OrdinaryBackwardSignals,
        digest: &str,
        generation: &str,
        fingerprint: &str,
    ) -> Result<(), CubeClDiagnosticCaptureError> {
        if self.fingerprint != fingerprint
            || self
                .authority_generation
                .as_deref()
                .is_some_and(|prior| prior != generation)
            || self
                .graph
                .as_ref()
                .is_some_and(|graph| graph.batch != signals.batch)
            || self
                .evidence_hashes
                .get("activation_cache")
                .is_some_and(|cache| cache != &signals.cache_digest)
        {
            return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
        }
        self.authority_generation = Some(generation.to_owned());
        self.evidence_hashes
            .insert("diagnostic_capture", digest.to_owned());
        self.backward = Some(signals);
        self.generation = generation.to_owned();
        self.rehash();
        Ok(())
    }

    fn rehash(&mut self) {
        let mut identity = Sha256::new();
        identity.update(b"kamerton:rust_cubecl:ordinary-inspection:1\0");
        identity.update(self.configuration.as_bytes());
        identity.update(self.generation.as_bytes());
        identity.update(self.parameter_sha256.as_bytes());
        for (role, digest) in &self.evidence_hashes {
            identity.update(role.as_bytes());
            identity.update(&[0]);
            identity.update(digest.as_bytes());
        }
        self.identity = identity.finalize_hex();
    }
}

impl ReadOnlyDiagnosticEngineSnapshot for OrdinaryEngineSnapshot {
    fn configuration_sha256(&self) -> &str {
        &self.configuration
    }
    fn parameter_generation_id(&self) -> &str {
        &self.generation
    }
    fn snapshot_identity_sha256(&self) -> &str {
        &self.identity
    }
    fn parameter(&self, index: usize) -> Option<&DiagnosticNumericSeries> {
        self.parameters.get(index)
    }
    fn parameter_gradient(&self, index: usize) -> Option<&DiagnosticNumericSeries> {
        self.gradients.as_ref()?.get(index)
    }
    fn per_sample_losses(&self) -> Option<&DiagnosticNumericSeries> {
        self.backward.as_ref()?.losses.as_ref()
    }
    fn layer_signal(
        &self,
        index: usize,
        signal: DiagnosticLayerSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        match signal {
            DiagnosticLayerSignal::Activation => self.graph.as_ref()?.layers.get(index),
            DiagnosticLayerSignal::ActivationGradient => {
                let backward = self.backward.as_ref()?;
                if index == backward.block_count {
                    backward.output.as_ref()
                } else {
                    backward.layers.as_ref()?.get(index)
                }
            }
        }
    }
    fn neuron_signal(
        &self,
        index: usize,
        signal: DiagnosticNeuronSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        match signal {
            DiagnosticNeuronSignal::Activation => Some(&self.graph.as_ref()?.neurons.get(index)?.0),
            DiagnosticNeuronSignal::GatePreactivation => {
                Some(&self.graph.as_ref()?.neurons.get(index)?.1)
            }
            DiagnosticNeuronSignal::Gradient => {
                self.backward.as_ref()?.neurons.as_ref()?.get(index)
            }
        }
    }
}
