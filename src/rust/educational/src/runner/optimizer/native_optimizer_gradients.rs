//! Runner-owned gradient provenance and the consumer-owned optimizer read adapter.

use crate::configuration::AdmittedConfiguration;
use crate::data_type::TensorView;
use crate::engine::{self, GraphBackwardResult, GraphTarget, InitializedEngine};
use crate::optimizer::{
    OptimizerGradientDescriptor, OptimizerGradientSource, OptimizerGradientSourceError,
};
use kamerton_host_runner::gradient_source::copy_gradient_slice;

use super::super::{NativeOptimizerError, RequestParseError};
use super::optimizer_phase_identity::OptimizerPhaseIdentity;

/// Real native backward output accompanied by private original-source phase provenance.
///
/// Only runner composition constructs this value. The engine gradient registry still contains
/// exactly its entries and source parameter generation; artifact authority stays runner-owned.
#[derive(Debug)]
pub struct NativeOptimizerGradients {
    result: GraphBackwardResult,
    pub(in crate::runner) phase: OptimizerPhaseIdentity,
}

impl NativeOptimizerGradients {
    /// Borrows the native loss, input gradient, and canonical parameter gradients.
    #[must_use]
    pub const fn result(&self) -> &GraphBackwardResult {
        &self.result
    }
}

/// Evaluates native forward/backward with original input/target provenance captured beforehand.
///
/// # Errors
///
/// Returns an existing configuration, execution, tensor, or graph refusal. Forward/backward retain
/// their normal one-use-cache law, including consumption once numerical backward work begins.
pub fn evaluate_optimizer_gradients(
    engine: &mut InitializedEngine,
    configuration: &AdmittedConfiguration,
    input: &TensorView<'_, f32>,
    target: &GraphTarget<'_>,
) -> Result<NativeOptimizerGradients, NativeOptimizerError> {
    evaluate_optimizer_phase(engine, configuration, input, target).map(|(_, gradients)| gradients)
}

pub(in crate::runner) fn evaluate_optimizer_phase(
    engine: &mut InitializedEngine,
    configuration: &AdmittedConfiguration,
    input: &TensorView<'_, f32>,
    target: &GraphTarget<'_>,
) -> Result<(engine::GraphForwardResult, NativeOptimizerGradients), NativeOptimizerError> {
    if engine.model_configuration() != *configuration.model_configuration() {
        return Err(engine::EngineStateError::ModelConfigurationMismatch.into());
    }
    let workload = configuration.workload_configuration().copied().ok_or(
        crate::configuration::ConfigurationError::Semantic(
            "optimizer gradients require a workload",
        ),
    )?;
    let document = super::super::json_parser::parse_json(&configuration.serialize()?)?;
    let execution = document
        .object_members()
        .and_then(|members| {
            members
                .iter()
                .find(|(name, _)| name.as_ref() == "execution_configuration")
        })
        .ok_or(RequestParseError::Schema(
            "missing admitted execution configuration",
        ))?;
    let profile = super::super::protocol::execution_resolution::resolve_execution(
        &super::super::request_schema::parse_execution(execution.1.clone())?,
    )?;
    engine::validate_graph_target(engine.model_configuration(), workload, target)
        .map_err(engine::GraphExecutionError::from)?;
    let phase =
        OptimizerPhaseIdentity::capture(configuration, engine.parameter_registry(), input, target)?;
    let prediction = engine::forward(engine, workload, input, phase.batch_identity(), profile)?;
    let result = engine::backward(engine, &prediction, target, phase.batch_identity())?;
    Ok((prediction, NativeOptimizerGradients { result, phase }))
}

impl OptimizerGradientSource for NativeOptimizerGradients {
    fn gradient_count(&self) -> Result<u64, OptimizerGradientSourceError> {
        u64::try_from(self.result.gradient_registry().len())
            .map_err(|_| OptimizerGradientSourceError)
    }

    fn source_parameter_generation_id(&self) -> Result<String, OptimizerGradientSourceError> {
        Ok(self
            .result
            .gradient_registry()
            .source_parameter_generation_id()
            .to_owned())
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerGradientDescriptor, OptimizerGradientSourceError> {
        let index = usize::try_from(index).map_err(|_| OptimizerGradientSourceError)?;
        let entry = self
            .result
            .gradient_registry()
            .entries()
            .get(index)
            .ok_or(OptimizerGradientSourceError)?;
        Ok(OptimizerGradientDescriptor::new(
            entry.canonical_name().to_owned(),
            entry.tensor().shape().clone(),
        ))
    }

    fn copy_gradient_block(
        &self,
        gradient_index: u64,
        element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), OptimizerGradientSourceError> {
        let index = usize::try_from(gradient_index).map_err(|_| OptimizerGradientSourceError)?;
        let entries = self.result.gradient_registry().entries();
        let values = entries.get(index).map(|entry| entry.tensor().values());
        copy_gradient_slice(values, element_offset, destination)
    }
}
