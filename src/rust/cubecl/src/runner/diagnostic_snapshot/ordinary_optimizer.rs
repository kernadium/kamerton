//! Read-only moments/products over an already authenticated native descriptor/state pair.
use super::{
    CubeClDiagnosticCaptureError,
    optimizer_values::{capture_first_codebook, decode_q8, parameter_products, series},
};
use crate::optimizer::{
    CohortLayout, InspectedMoment, InspectedOptimizerState, OptimizerMomentKind,
};
use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan};
use kamerton_cryptography::Sha256;
use kamerton_diagnostics::{
    DiagnosticNumericSeries, DiagnosticOptimizerParameterSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
};
use kamerton_tensorpack::TensorRecord;

pub(crate) struct OrdinaryOptimizerSnapshot {
    configuration: String,
    generation: String,
    identity: String,
    variant: &'static str,
    parameters: Vec<DiagnosticOptimizerParameterSnapshot>,
    codebook: Option<DiagnosticNumericSeries>,
}

impl OrdinaryOptimizerSnapshot {
    pub(crate) fn capture(
        configuration: &AdmittedConfiguration,
        state: InspectedOptimizerState,
        generation: &str,
        descriptor_sha256: &str,
        state_sha256: &str,
    ) -> Result<Self, CubeClDiagnosticCaptureError> {
        let plan = ParameterShapePlan::new(configuration.model_configuration());
        let layout = CohortLayout::derive_from_model(configuration.model_configuration())?;
        let first_products = words(
            state
                .products(OptimizerMomentKind::First)
                .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?,
        );
        let second_products = words(
            state
                .products(OptimizerMomentKind::Second)
                .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?,
        );
        let mut parameters = Vec::new();
        for index in 0..plan.parameter_count() {
            let descriptor = plan
                .descriptor(index)
                .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
            let (first, q8) = moment(
                state
                    .moment(index, OptimizerMomentKind::First)
                    .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?,
            )?;
            let (second, second_q8) = moment(
                state
                    .moment(index, OptimizerMomentKind::Second)
                    .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?,
            )?;
            if q8 != second_q8 {
                return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
            }
            let (first_beta, second_beta) =
                parameter_products(layout, &descriptor, &first_products, &second_products)?;
            parameters.push(DiagnosticOptimizerParameterSnapshot::new(
                first,
                second,
                first_beta,
                second_beta,
                q8,
            )?);
        }
        let codebook = parameters
            .iter()
            .any(DiagnosticOptimizerParameterSnapshot::uses_blockwise_q8)
            .then(capture_first_codebook)
            .transpose()?;
        let mut identity = Sha256::new();
        identity.update(b"kamerton:rust_cubecl:ordinary-optimizer-inspection:1\0");
        for value in [
            configuration.configuration_sha256(),
            generation,
            descriptor_sha256,
            state_sha256,
        ] {
            identity.update(value.as_bytes());
        }
        Ok(Self {
            configuration: configuration.configuration_sha256().to_owned(),
            generation: generation.to_owned(),
            identity: identity.finalize_hex(),
            variant: state.variant().identifier(),
            parameters,
            codebook,
        })
    }
}

fn words(record: &TensorRecord) -> Vec<f32> {
    record
        .payload()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn moment(
    value: InspectedMoment<'_>,
) -> Result<(DiagnosticNumericSeries, bool), CubeClDiagnosticCaptureError> {
    match value {
        InspectedMoment::Binary32(record) => Ok((series(&words(record))?, false)),
        InspectedMoment::BlockwiseQ8 {
            kind,
            codes,
            scales,
        } => Ok((series(&decode_q8(kind, codes, &words(scales))?)?, true)),
    }
}

impl ReadOnlyDiagnosticOptimizerSnapshot for OrdinaryOptimizerSnapshot {
    fn configuration_sha256(&self) -> &str {
        &self.configuration
    }
    fn parameter_generation_id(&self) -> &str {
        &self.generation
    }
    fn snapshot_identity_sha256(&self) -> &str {
        &self.identity
    }
    fn optimizer_variant_id(&self) -> &str {
        self.variant
    }
    fn first_moment_codebook(&self) -> Option<&DiagnosticNumericSeries> {
        self.codebook.as_ref()
    }
    fn parameter_state(&self, index: usize) -> Option<&DiagnosticOptimizerParameterSnapshot> {
        self.parameters.get(index)
    }
}
