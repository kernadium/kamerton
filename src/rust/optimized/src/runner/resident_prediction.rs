//! Ordinary bounded resident forward: one input decode per K, one owner, N actual completions.

use super::{
    publication::{Product, provenance},
    state, tensors,
};
use crate::engine::{LogicalTensor, PreparedPredictionInput, ResidentPredictionOwner};
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::{
    operation_error::OperationFailure,
    ordinary_session::{PreparedSession, admit_session_forward_sequence},
    request_roles::forward_sequence,
    training_state::bytes,
};
use kamerton_runner_support::{
    AuthenticatedInputs, RunnerInvocation, ordinary_session::SessionWorkMode,
};

pub(super) fn handles(request: &EngineRequest) -> bool {
    request.verb() == "forward" && forward_sequence::is_sequence(request)
}

pub(super) fn preflight(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
) -> Result<(), OperationFailure> {
    forward_sequence::authenticate_control(invocation.request_path(), request).map(|_| ())
}

pub(super) fn prepare(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<Product, OperationFailure> {
    let mut prepared = PreparedForward::new(request, inputs, SessionWorkMode::Exact)?;
    prepared.run(prepared.work_limit())?;
    prepared.finish()
}

/// One ordinary finite request's loaded model, bound inputs and private reusable destination.
pub(super) struct PreparedForward {
    owner: ResidentPredictionOwner,
    batches: Vec<PreparedPredictionInput>,
    output: LogicalTensor,
    tracker: forward_sequence::ForwardPrefixTracker,
}

impl PreparedForward {
    pub(super) fn new(
        request: &EngineRequest,
        inputs: &AuthenticatedInputs,
        mode: SessionWorkMode,
    ) -> Result<Self, OperationFailure> {
        let configuration = admit_session_forward_sequence(request)?;
        let sources = forward_sequence::sources(request).map_err(OperationFailure::usage)?;
        let work = forward_sequence::ForwardWork::decode(
            bytes(inputs, forward_sequence::CONTROL_ROLE)?,
            sources.len(),
            mode,
        )
        .map_err(OperationFailure::usage)?;
        let batches = sources
            .iter()
            .map(|source| tensors::input(request, inputs, &configuration, source.name()))
            .collect::<Result<Vec<_>, _>>()?;
        let batch_size = tensors::workload_batch(&configuration)?;
        let owner = ResidentPredictionOwner::new(state::graph(request, inputs, configuration)?)?;
        let batches = batches
            .into_iter()
            .map(|input| owner.bind_input(input, batch_size))
            .collect::<Result<Vec<_>, _>>()?;
        let output = owner.allocate_output()?;
        Ok(Self {
            owner,
            batches,
            output,
            tracker: forward_sequence::ForwardPrefixTracker::new(work),
        })
    }

    pub(super) const fn work_limit(&self) -> usize {
        self.tracker.work_limit()
    }
}

impl PreparedSession for PreparedForward {
    type Product = Product;
    type Failure = OperationFailure;

    fn run(&mut self, count: usize) -> Result<u64, OperationFailure> {
        let ((), completed) = self.tracker.run_prefix(
            &mut self.owner,
            &self.batches,
            count,
            |owner, input| owner.predict_into(input, &mut self.output),
            ResidentPredictionOwner::completed_forward_count,
        )?;
        Ok(completed)
    }

    fn finish(mut self) -> Result<Product, OperationFailure> {
        self.tracker
            .close_for_finish(self.owner.completed_forward_count())?;
        let bytes = kamerton_tensorpack::encode_tensorpack(vec![self.output.record("output")?])
            .map_err(OperationFailure::failed)?;
        Ok(Product::ordinary(vec![("output", bytes)], provenance()))
    }
}

#[cfg(test)]
mod when_prepared_lifecycle_is_closed_tests;
