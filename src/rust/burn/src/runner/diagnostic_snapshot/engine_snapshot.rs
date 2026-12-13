//! rust_burn engine snapshot capture over one explicit complete parameter readback.

use burn::tensor::{TensorData, Transaction};
use kamerton_configuration::ParameterShapePlan;
use kamerton_diagnostics::{
    DiagnosticLayerSignal, DiagnosticNeuronSignal, DiagnosticNumericMatrix,
    DiagnosticNumericSeries, DiagnosticSnapshotIdentity as SnapshotIdentity,
    MATRIX_VALUES_SERIES_IDENTITY, ReadOnlyDiagnosticEngineSnapshot,
};

use super::BurnDiagnosticCaptureError;
use crate::engine::{BurnParameterReadbackError, binary32_payload};
use crate::runner::BurnTrainingState;

pub(super) struct BurnDiagnosticEngineSnapshot {
    configuration_sha256: String,
    parameter_generation_id: String,
    snapshot_identity_sha256: String,
    parameters: Box<[DiagnosticNumericSeries]>,
    runtime: Option<super::runtime_signals::RuntimeSignals>,
    backward: Option<super::backward_signals::BackwardSignals>,
}

pub(crate) struct BurnPrivateForwardCapture {
    snapshot: BurnDiagnosticEngineSnapshot,
    authority: crate::engine::BurnForwardSnapshotAuthority,
}

pub(super) fn capture(
    state: &BurnTrainingState,
) -> Result<BurnDiagnosticEngineSnapshot, BurnDiagnosticCaptureError> {
    let engine = state.engine();
    if engine.configuration_sha256() != state.configuration().configuration_sha256()
        || engine.model_configuration() != *state.configuration().model_configuration()
        || engine.parameter_generation_id().as_str()
            != state.optimizer_state().parameter_generation_id()
    {
        return Err(BurnDiagnosticCaptureError::ConfigurationMismatch);
    }
    let parameters = capture_parameters(engine)?;
    let configuration_sha256 = copy_text(state.configuration().configuration_sha256())?;
    let parameter_generation_id = copy_text(engine.parameter_generation_id().as_str())?;
    let runtime = capture_runtime(state.configuration(), engine)?;
    let snapshot_identity_sha256 = snapshot_identity(
        &configuration_sha256,
        &parameter_generation_id,
        &parameters,
        runtime.as_ref(),
        None,
    );
    Ok(BurnDiagnosticEngineSnapshot {
        configuration_sha256,
        parameter_generation_id,
        snapshot_identity_sha256,
        parameters: parameters.into_boxed_slice(),
        runtime,
        backward: None,
    })
}

pub(super) fn capture_private_forward(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    engine: &crate::InitializedBurnEngine,
    forward: &crate::BurnGraphForwardResult,
) -> Result<BurnPrivateForwardCapture, BurnDiagnosticCaptureError> {
    if configuration.configuration_sha256() != engine.configuration_sha256()
        || configuration.model_configuration() != &engine.model_configuration()
        || forward.parameter_generation_id() != engine.parameter_generation_id()
    {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let (_, cache) = engine
        .diagnostic_tape()
        .ok_or(BurnDiagnosticCaptureError::StateMismatch)?;
    let authority = cache
        .snapshot_authority(forward)
        .ok_or(BurnDiagnosticCaptureError::StateMismatch)?;
    let parameters = capture_parameters(engine)?;
    let runtime =
        capture_runtime(configuration, engine)?.ok_or(BurnDiagnosticCaptureError::StateMismatch)?;
    let snapshot = BurnDiagnosticEngineSnapshot {
        configuration_sha256: copy_text(engine.configuration_sha256())?,
        parameter_generation_id: copy_text(engine.parameter_generation_id().as_str())?,
        snapshot_identity_sha256: snapshot_identity(
            engine.configuration_sha256(),
            engine.parameter_generation_id().as_str(),
            &parameters,
            Some(&runtime),
            None,
        ),
        parameters: parameters.into_boxed_slice(),
        runtime: Some(runtime),
        backward: None,
    };
    Ok(BurnPrivateForwardCapture {
        snapshot,
        authority,
    })
}

pub(super) fn capture_private_backward(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    engine: &crate::InitializedBurnEngine,
    forward: &crate::BurnGraphForwardResult,
    backward: &crate::BurnGraphBackwardResult,
    captured: BurnPrivateForwardCapture,
) -> Result<BurnDiagnosticEngineSnapshot, BurnDiagnosticCaptureError> {
    if !captured.authority.matches_forward(forward)
        || captured.snapshot.configuration_sha256 != engine.configuration_sha256()
        || captured.snapshot.parameter_generation_id != engine.parameter_generation_id().as_str()
    {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let backward = super::backward_signals::capture(configuration, engine, forward, backward)?;
    Ok(join_backward(captured.snapshot, backward))
}

fn join_backward(
    mut snapshot: BurnDiagnosticEngineSnapshot,
    backward: super::backward_signals::BackwardSignals,
) -> BurnDiagnosticEngineSnapshot {
    snapshot.snapshot_identity_sha256 = snapshot_identity(
        &snapshot.configuration_sha256,
        &snapshot.parameter_generation_id,
        &snapshot.parameters,
        snapshot.runtime.as_ref(),
        Some(&backward),
    );
    snapshot.backward = Some(backward);
    snapshot
}

fn capture_parameters(
    engine: &crate::InitializedBurnEngine,
) -> Result<Vec<DiagnosticNumericSeries>, BurnDiagnosticCaptureError> {
    let plan = ParameterShapePlan::new(&engine.model_configuration());
    let expected_count = usize::try_from(plan.parameter_count())
        .map_err(|_error| BurnDiagnosticCaptureError::StateMismatch)?;
    if engine.parameter_registry().len() != expected_count {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let mut transaction = Transaction::default();
    for (index, parameter) in engine.parameter_registry().entries().iter().enumerate() {
        let descriptor = plan.descriptor(
            u64::try_from(index).map_err(|_error| BurnDiagnosticCaptureError::StateMismatch)?,
        )?;
        if parameter.canonical_name() != descriptor.canonical_name()
            || parameter.shape() != descriptor.shape()
        {
            return Err(BurnDiagnosticCaptureError::StateMismatch);
        }
        transaction = parameter.register_readback(transaction);
    }
    let data = transaction
        .try_execute()
        .map_err(|error| BurnDiagnosticCaptureError::Runtime {
            detail: format!("{error:?}"),
        })?;
    if data.len() != expected_count {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let mut parameters = Vec::new();
    parameters
        .try_reserve_exact(expected_count)
        .map_err(|_error| BurnDiagnosticCaptureError::AllocationFailed)?;
    for (parameter, data) in engine.parameter_registry().entries().iter().zip(data) {
        parameters.push(read_parameter(parameter, &data)?);
    }
    Ok(parameters)
}

fn capture_runtime(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    engine: &crate::InitializedBurnEngine,
) -> Result<Option<super::runtime_signals::RuntimeSignals>, BurnDiagnosticCaptureError> {
    let Some((tape, cache)) = engine.diagnostic_tape() else {
        return Ok(None);
    };
    let model = configuration.model_configuration();
    let batch = usize::try_from(
        configuration
            .workload_configuration()
            .ok_or(BurnDiagnosticCaptureError::StateMismatch)?
            .batch_size(),
    )
    .map_err(|_| BurnDiagnosticCaptureError::StateMismatch)?;
    if cache.parameter_generation_id() != engine.parameter_generation_id()
        || !tape.require_shapes(
            batch,
            model.model_width() as usize,
            model.intermediate_width() as usize,
            model.block_count() as usize,
            burn::tensor::DType::from(engine.compute_dtype()),
        )
    {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    super::runtime_signals::capture(tape, cache.batch_identity()).map(Some)
}

fn read_parameter(
    parameter: &crate::engine::BurnParameterRegistryEntry,
    data: &TensorData,
) -> Result<DiagnosticNumericSeries, BurnDiagnosticCaptureError> {
    let payload =
        binary32_payload(parameter.shape().dimensions(), data).map_err(|error| match error {
            BurnParameterReadbackError::AllocationFailed => {
                BurnDiagnosticCaptureError::AllocationFailed
            }
            BurnParameterReadbackError::ShapeOrDataTypeMismatch => {
                BurnDiagnosticCaptureError::InvalidDeviceTensor {
                    canonical_name: parameter.canonical_name().to_owned(),
                }
            }
            BurnParameterReadbackError::NonFiniteValue { .. } => {
                BurnDiagnosticCaptureError::NonFiniteDeviceTensor {
                    canonical_name: parameter.canonical_name().to_owned(),
                }
            }
        })?;
    let (words, remainder) = payload.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(words.len())
        .map_err(|_error| BurnDiagnosticCaptureError::AllocationFailed)?;
    values.extend(
        words
            .iter()
            .map(|word| f64::from(f32::from_bits(u32::from_le_bytes(*word)))),
    );
    Ok(DiagnosticNumericSeries::new(&values)?)
}

impl ReadOnlyDiagnosticEngineSnapshot for BurnDiagnosticEngineSnapshot {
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
        self.backward
            .as_ref()?
            .parameter_gradients
            .get(parameter_index)
    }

    fn per_sample_losses(&self) -> Option<&DiagnosticNumericSeries> {
        self.backward.as_ref()?.per_sample_losses()
    }

    fn layer_signal(
        &self,
        layer_ordinal: usize,
        signal: DiagnosticLayerSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        let runtime = self.runtime.as_ref()?;
        if signal == DiagnosticLayerSignal::ActivationGradient {
            return None;
        }
        if layer_ordinal == runtime.blocks.len() {
            Some(&runtime.final_activation)
        } else {
            runtime
                .blocks
                .get(layer_ordinal)
                .map(|block| &block.residual_output)
        }
    }

    fn neuron_signal(
        &self,
        block_number: usize,
        signal: DiagnosticNeuronSignal,
    ) -> Option<&DiagnosticNumericMatrix> {
        let block = self.runtime.as_ref()?.blocks.get(block_number)?;
        match signal {
            DiagnosticNeuronSignal::Activation => Some(&block.activation),
            DiagnosticNeuronSignal::GatePreactivation => Some(&block.gate_preactivation),
            DiagnosticNeuronSignal::Gradient => None,
        }
    }

    fn parameter(&self, parameter_index: usize) -> Option<&DiagnosticNumericSeries> {
        self.parameters.get(parameter_index)
    }
}

fn snapshot_identity(
    configuration_sha256: &str,
    generation_id: &str,
    parameters: &[DiagnosticNumericSeries],
    runtime: Option<&super::runtime_signals::RuntimeSignals>,
    backward: Option<&super::backward_signals::BackwardSignals>,
) -> String {
    let mut identity = SnapshotIdentity::new(
        "kamerton.burn-diagnostic-engine-snapshot/v1",
        configuration_sha256,
        generation_id,
    );
    if let Some(runtime) = runtime {
        identity.append_text("forward_stores_observed");
        identity.append_text(&runtime.batch_identity);
        for (index, block) in runtime.blocks.iter().enumerate() {
            for (field, values) in [
                ("activation", &block.activation),
                ("gate", &block.gate_preactivation),
                ("residual", &block.residual_output),
            ] {
                identity.append_matrix(
                    &format!("{field}:{index}"),
                    Some(MATRIX_VALUES_SERIES_IDENTITY),
                    values,
                );
            }
        }
        identity.append_matrix(
            "final_activation",
            Some(MATRIX_VALUES_SERIES_IDENTITY),
            &runtime.final_activation,
        );
    } else {
        identity.append_text("runtime_evidence_unavailable");
    }
    for (index, parameter) in parameters.iter().enumerate() {
        identity.append_series(&format!("parameter:{index}"), parameter);
    }
    if let Some(backward) = backward {
        backward.append_identity(&mut identity);
    }
    identity.finish()
}

fn copy_text(value: &str) -> Result<String, BurnDiagnosticCaptureError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| BurnDiagnosticCaptureError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}

#[cfg(test)]
mod when_forward_store_identity_is_bound_tests;
