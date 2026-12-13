//! Private phase provenance captured at composition before any compute conversion.
//!
//! These are exact canonical input/target TensorPack identities, not post-rounding surrogates.
//! The phase lives beside native gradients, never in the engine's public gradient registry.

use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};

use crate::configuration::{AdmittedConfiguration, InitializationRecord};
use crate::data_type::{TensorElement, TensorView};
use crate::engine::{EngineStateError, GraphTarget, ParameterGenerationId, ParameterRegistry};
use crate::optimizer::{OptimizerFreezeSelection, OptimizerStepError};

use super::super::NativeOptimizerError;

#[derive(Debug)]
pub(in crate::runner) struct OptimizerPhaseIdentity {
    configuration_sha256: String,
    parameter_fingerprint_sha256: String,
    input: ContentIdentity,
    target: ContentIdentity,
}

#[derive(Debug)]
struct ContentIdentity {
    byte_count: u64,
    sha256: String,
}

impl OptimizerPhaseIdentity {
    pub(in crate::runner) fn from_snapshot(
        configuration: &AdmittedConfiguration,
        fingerprint: String,
        input: &kamerton_contracts::v1::ArtifactReference,
        target: &kamerton_contracts::v1::ArtifactReference,
    ) -> Result<Self, super::super::operation_error::OperationFailure> {
        let identity = |artifact: &kamerton_contracts::v1::ArtifactReference| {
            Ok::<_, super::super::operation_error::OperationFailure>(ContentIdentity {
                byte_count: super::super::training::training_state::extent(artifact)?,
                sha256: artifact.sha256().to_owned(),
            })
        };
        Ok(Self {
            configuration_sha256: configuration.configuration_sha256().to_owned(),
            parameter_fingerprint_sha256: fingerprint,
            input: identity(input)?,
            target: identity(target)?,
        })
    }

    pub(in crate::runner) fn capture(
        configuration: &AdmittedConfiguration,
        parameters: &ParameterRegistry,
        input: &TensorView<'_, f32>,
        target: &GraphTarget<'_>,
    ) -> Result<Self, NativeOptimizerError> {
        let input = content_identity("input", input, ElementDataType::Binary32, f32::to_le_bytes)?;
        let target = match target {
            GraphTarget::MeanSquaredError(view) => {
                content_identity("target", view, ElementDataType::Binary32, f32::to_le_bytes)?
            }
            GraphTarget::SoftmaxCrossEntropy(view) => content_identity(
                "target",
                view,
                ElementDataType::Unsigned32,
                u32::to_le_bytes,
            )?,
        };
        Ok(Self {
            configuration_sha256: configuration.configuration_sha256().to_owned(),
            parameter_fingerprint_sha256: parameters.parameter_fingerprint_sha256().to_owned(),
            input,
            target,
        })
    }

    pub(in crate::runner) fn require_configuration(
        &self,
        configuration: &AdmittedConfiguration,
    ) -> Result<(), NativeOptimizerError> {
        if self.configuration_sha256 != configuration.configuration_sha256() {
            return Err(crate::configuration::ConfigurationError::Authentication(
                "optimizer phase configuration differs from gradient evaluation",
            )
            .into());
        }
        Ok(())
    }

    pub(in crate::runner) fn batch_identity(&self) -> &str {
        &self.input.sha256
    }

    pub(in crate::runner) fn next_generation(
        &self,
        parameters: &ParameterRegistry,
        optimizer_fingerprint: &str,
        initialization: &InitializationRecord,
        freeze: &OptimizerFreezeSelection,
    ) -> Result<ParameterGenerationId, NativeOptimizerError> {
        // Engine-private v2 replaces v1's three raw persisted optimizer members with the exact
        // logical live-state fingerprint. Incoming generations and reset derivations are adopted
        // unchanged; checkpoint/resume alone does not change this numerical-state identity.
        if self.parameter_fingerprint_sha256 != parameters.parameter_fingerprint_sha256() {
            return Err(EngineStateError::ParameterFingerprintMismatch.into());
        }
        let generation =
            kamerton_host_runner::parameter_adapters::optimizer_transaction_generation_sha256(
                "rust_educational",
                kamerton_host_runner::parameter_adapters::HostOptimizerPhaseIdentity {
                    configuration_sha256: &self.configuration_sha256,
                    parameter_generation_id: parameters.generation_id(),
                    parameter_fingerprint_sha256: parameters.parameter_fingerprint_sha256(),
                    optimizer_fingerprint,
                    input_byte_count: self.input.byte_count,
                    input_sha256: &self.input.sha256,
                    target_byte_count: self.target.byte_count,
                    target_sha256: &self.target.sha256,
                },
                &initialization
                    .serialize()
                    .map_err(OptimizerStepError::from)?,
                freeze,
            );
        ParameterGenerationId::parse(generation)
            .map_err(|_| EngineStateError::ParameterGenerationMismatch.into())
    }
}

fn content_identity<Element: TensorElement + Copy>(
    name: &str,
    view: &TensorView<'_, Element>,
    data_type: ElementDataType,
    bytes: fn(Element) -> [u8; 4],
) -> Result<ContentIdentity, NativeOptimizerError> {
    let count = usize::try_from(view.shape().element_count())
        .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    let extent = count
        .checked_mul(4)
        .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(extent)
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    match view.shape().dimensions() {
        [rows, columns] => {
            for row in 0..*rows {
                for column in 0..*columns {
                    payload.extend_from_slice(&bytes(
                        *view
                            .value_at(&[row, column])
                            .map_err(|_| OptimizerStepError::GradientInventoryMismatch)?,
                    ));
                }
            }
        }
        [rows] => {
            for row in 0..*rows {
                payload.extend_from_slice(&bytes(
                    *view
                        .value_at(&[row])
                        .map_err(|_| OptimizerStepError::GradientInventoryMismatch)?,
                ));
            }
        }
        _ => return Err(OptimizerStepError::GradientInventoryMismatch.into()),
    }
    let record = TensorRecord::new(
        TensorName::parse(name).map_err(EngineStateError::from)?,
        data_type,
        view.shape().dimensions().to_vec(),
        payload,
    )
    .map_err(EngineStateError::from)?;
    let pack = encode_tensorpack(vec![record]).map_err(EngineStateError::from)?;
    Ok(ContentIdentity {
        byte_count: pack.len() as u64,
        sha256: sha256_hex(&pack),
    })
}
