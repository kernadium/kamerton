//! One prepared native reset pair, fully serialized before atomic engine/optimizer adoption.

use super::super::operation_error::OperationFailure;
use super::super::optimizer::native_optimizer::dump_optimizer;
use super::super::optimizer::native_optimizer_transaction::{
    NativeParameterTransaction, completed_values,
};
use super::super::optimizer::optimizer_parameter_source::RegistryParameterSource;
use crate::configuration::{AdmittedConfiguration, InitializationRecord, ParameterShapePlan};
use crate::engine::{InitializedEngine, ParameterGenerationId, ParameterUpdate};
use crate::optimizer::{
    self, OptimizerResetCoordinate, OptimizerResetError, OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
};
use kamerton_cryptography::sha256_hex;

pub(in crate::runner) struct ResetAction<'input> {
    pub(in crate::runner) coordinates: &'input [OptimizerResetCoordinate],
    pub(in crate::runner) ledger: &'input [u8],
    pub(in crate::runner) request_sha256: &'input str,
}

pub(in crate::runner) struct ResetResult {
    pub(in crate::runner) members: Vec<(&'static str, Vec<u8>)>,
    pub(in crate::runner) source_configuration_sha256: String,
}

pub(in crate::runner) struct PreparedReset<'source> {
    parameters: ParameterUpdate,
    optimizer: OptimizerStateAndLedger,
    source_optimizer: OptimizerStateArtifactPayloads,
    configuration: &'source AdmittedConfiguration,
    initialization: &'source InitializationRecord,
    result: ResetResult,
}

impl<'source> PreparedReset<'source> {
    pub(in crate::runner) fn prepare(
        engine: &InitializedEngine,
        current: &OptimizerStateAndLedger,
        initialization: &'source InitializationRecord,
        configuration: &'source AdmittedConfiguration,
        action: ResetAction<'_>,
    ) -> Result<Self, OperationFailure> {
        if engine.model_configuration() != *configuration.model_configuration() {
            return Err(OperationFailure::usage(
                "reset model and native owner differ",
            ));
        }
        let source_optimizer = dump_optimizer(
            engine.parameter_registry(),
            current,
            configuration,
            initialization,
        )?;
        let source_configuration_sha256 = current
            .optimizer_state()
            .source_state_configuration_sha256()
            .ok_or_else(|| OperationFailure::usage("source reset descriptor absent"))?
            .to_owned();
        let plan = ParameterShapePlan::new(configuration.model_configuration());
        let candidate = candidate(engine, current, initialization, configuration, action)?;
        let (source, optimizer, event) = candidate.into_parts();
        let generation = ParameterGenerationId::parse(
            source
                .parameter_generation_id()
                .map_err(OperationFailure::failed)?,
        )
        .map_err(OperationFailure::failed)?;
        let parameters = ParameterUpdate::prepare(
            engine,
            generation,
            completed_values(&plan, source.as_ref()).map_err(OperationFailure::failed)?,
        )?;
        let bytes = parameters.capture()?.into_parts().0;
        let payloads = dump_optimizer(
            parameters.parameters(),
            &optimizer,
            configuration,
            initialization,
        )?;
        let (descriptor, tensorpack, ledger) = payloads.into_parts();
        Ok(Self {
            parameters,
            optimizer,
            source_optimizer,
            configuration,
            initialization,
            result: ResetResult {
                source_configuration_sha256,
                members: vec![
                    ("next_parameters", bytes),
                    ("next_optimizer_state", descriptor),
                    ("next_optimizer_state_tensorpack", tensorpack),
                    ("next_neuron_reset_ledger", ledger),
                    ("neuron_reset_event", event),
                ],
            },
        })
    }

    pub(in crate::runner) fn adopt(
        self,
        engine: &mut InitializedEngine,
        current: &mut OptimizerStateAndLedger,
    ) -> Result<ResetResult, OperationFailure> {
        if dump_optimizer(
            engine.parameter_registry(),
            current,
            self.configuration,
            self.initialization,
        )? != self.source_optimizer
        {
            return Err(OperationFailure::failed(
                "reset source state changed before adoption",
            ));
        }
        self.parameters.adopt(engine)?;
        *current = self.optimizer;
        Ok(self.result)
    }
}

fn candidate(
    engine: &InitializedEngine,
    current: &OptimizerStateAndLedger,
    initialization: &InitializationRecord,
    configuration: &AdmittedConfiguration,
    action: ResetAction<'_>,
) -> Result<optimizer::OptimizerResetCandidate, OperationFailure> {
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let source = RegistryParameterSource::new(engine.parameter_registry());
    let ledger_sha256 = sha256_hex(action.ledger);
    let request = optimizer::OptimizerResetRequest::new(
        &source,
        current,
        action.coordinates,
        action.ledger,
        optimizer::OptimizerResetAuthorityValues {
            engine_id: "rust_educational",
            configuration_identity: optimizer::RESET_CONFIGURATION_IDENTITY,
            configuration_sha256: configuration.configuration_sha256(),
            current_parameter_generation_id: engine.parameter_generation_id(),
            initialization_record: initialization,
            generation_ledger_sha256: &ledger_sha256,
            action_identity_sha256: action.request_sha256,
            policy_identity_sha256: None,
            neuron_reset_prng_id: optimizer::neuron_reset_prng_identity()
                .map_err(OptimizerResetError::InvalidAuthority)?,
        },
    );
    let provider = super::reset_material::ResetMaterialProvider {
        configuration,
        initialization,
        generation: engine.parameter_generation_id(),
    };
    Ok(optimizer::reset_state(
        &plan,
        configuration
            .optimizer_configuration()
            .ok_or_else(|| OperationFailure::usage("reset requires optimizer"))?,
        configuration.configuration_sha256(),
        request,
        &provider,
        |generation| {
            NativeParameterTransaction::new(
                plan,
                engine.parameter_registry(),
                generation.to_owned(),
            )
            .map(
                |value| -> Box<dyn optimizer::OptimizerParameterUpdateTransaction> {
                    Box::new(value)
                },
            )
            .map_err(|_| OptimizerResetError::ParameterTransaction)
        },
    )?)
}
