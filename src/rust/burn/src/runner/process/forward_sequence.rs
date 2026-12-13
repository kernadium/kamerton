//! Bounded ordinary and framed forward through one loaded Burn prediction owner.

use super::{graph, parameter_authority::Failure};
use crate::engine::{
    BurnGraphForwardResult, BurnParameterGenerationId, BurnResidentPredictionOwner,
    capture_parameters,
};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::{ordinary_session::PreparedSession, request_roles::forward_sequence};
use kamerton_runner_support::{AuthenticatedInputs, ordinary_session::SessionWorkMode};

#[cfg(all(test, feature = "cpu"))]
thread_local! {
    static EXECUTION_WITNESSES: std::cell::RefCell<Vec<Box<dyn Fn() -> u64>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn prepare(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    generation: Option<BurnParameterGenerationId>,
) -> Result<super::PublishedPhase, Failure> {
    let mut prepared = PreparedForward::new(
        request,
        inputs,
        configuration,
        generation,
        SessionWorkMode::Exact,
    )?;
    prepared.run(prepared.work_limit())?;
    prepared.finish()
}

/// All state and input data are owned; no request borrow spans protocol frames.
pub(super) struct PreparedForward {
    owner: BurnResidentPredictionOwner,
    batches: Vec<graph::GraphSources>,
    output: Option<BurnGraphForwardResult>,
    tracker: forward_sequence::ForwardPrefixTracker,
}

impl PreparedForward {
    pub(super) fn new(
        request: &EngineRequest,
        inputs: &AuthenticatedInputs,
        configuration: &AdmittedConfiguration,
        generation: Option<BurnParameterGenerationId>,
        mode: SessionWorkMode,
    ) -> Result<Self, Failure> {
        let sources = forward_sequence::sources(request).map_err(|error| (2, error.to_string()))?;
        let control = inputs
            .bytes(forward_sequence::CONTROL_ROLE)
            .ok_or_else(|| (4, "forward control absent".into()))?;
        let work = forward_sequence::ForwardWork::decode(control, sources.len(), mode)
            .map_err(|error| (2, error.to_string()))?;
        let batches = sources
            .iter()
            .map(|source| {
                graph::sources_named(request, inputs, configuration, (source.name(), "target"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let parameters = graph::declared(request, "parameters")?;
        let bytes = inputs
            .bytes("parameters")
            .ok_or_else(|| (4, "parameter bytes absent".into()))?;
        let (engine, _fingerprint) =
            capture_parameters(configuration, bytes, parameters.sha256(), generation)
                .map_err(graph::state_failure)?;
        super::ordinary_capability::require(configuration.execution_configuration())?;
        let owner =
            BurnResidentPredictionOwner::new(engine).map_err(super::outcome::execution_failure)?;
        #[cfg(all(test, feature = "cpu"))]
        EXECUTION_WITNESSES.with(|witnesses| {
            witnesses
                .borrow_mut()
                .push(owner.actual_projection_counter())
        });
        Ok(Self {
            owner,
            batches,
            output: None,
            tracker: forward_sequence::ForwardPrefixTracker::new(work),
        })
    }

    pub(super) const fn work_limit(&self) -> usize {
        self.tracker.work_limit()
    }

    #[cfg(test)]
    pub(super) fn set_completion_primitive(
        &mut self,
        primitive: std::sync::Arc<dyn crate::engine::completion::BurnCompletionPrimitive>,
    ) {
        self.owner.set_completion_primitive(primitive);
    }

    fn run_prefix(&mut self, count: usize) -> Result<u64, Failure> {
        let (output, completed) = self
            .tracker
            .run_prefix(
                &mut self.owner,
                &self.batches,
                count,
                |owner, batch| {
                    owner
                        .predict(&batch.shape, &batch.values, &batch.batch_identity)
                        .map_err(super::outcome::operation_error)
                },
                BurnResidentPredictionOwner::completed_forward_count,
            )
            .map_err(super::outcome::operation_failure)?;
        self.output = Some(output);
        Ok(completed)
    }
}

impl PreparedSession for PreparedForward {
    type Product = super::PublishedPhase;
    type Failure = Failure;

    fn run(&mut self, count: usize) -> Result<u64, Failure> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_prefix(count)))
            .unwrap_or_else(|_| Err((1, "Burn ROCm forward panicked".into())))
    }

    fn finish(mut self) -> Result<super::PublishedPhase, Failure> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.tracker
                .close_for_finish(self.owner.completed_forward_count())
                .map_err(super::outcome::operation_failure)?;
            let output = self
                .output
                .ok_or_else(|| (1, "prepared prediction output absent".into()))?;
            let payload =
                graph::stored_payload(output.output_values(), output.activation_data_type());
            let bytes = graph::encode(
                "output",
                output.activation_data_type(),
                output.output_shape().dimensions(),
                payload,
            )?;
            Ok((
                vec![kamerton_runner_support::PublishedMember::new(
                    "output", bytes,
                )],
                super::outcome::provenance(None),
            ))
        }))
        .unwrap_or_else(|_| Err((1, "Burn ROCm forward panicked".into())))
    }
}

#[cfg(all(test, feature = "cpu"))]
pub(in crate::process) mod when_actual_sequence_is_executed_tests;
