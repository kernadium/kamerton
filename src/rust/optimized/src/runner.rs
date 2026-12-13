//! Engine-owned exact-route executable composition over authenticated family ports.

mod admission;
#[cfg(test)]
#[path = "../../test_support/canonical_comparison_optimizer.rs"]
mod canonical_comparison;
mod capabilities;
mod composition_error;
mod graph;
mod initialization;
mod memory;
mod memory_session;
pub use memory::{execute_envelope, execute_in_memory};
pub use memory_session::MemoryTrainingSession;
mod optimizer_adoption;
mod ordinary_session;
mod persistent_execution;
mod portable_execution;
mod producer_authentication;
mod publication;
mod reset;
mod resident_prediction;
mod resident_training;
mod retained;
mod selftest;
mod snapshots;
mod state;
mod tensors;
mod training;
#[cfg(test)]
pub(crate) use training::resident_sequence::execute_native_stop_sequence;

pub use composition_error::CompositionError;
pub use persistent_execution::persistent_execution;
pub use portable_execution::{DEFAULT_MINIMUM_WORK_PER_WORKER, compose_engine, portable_execution};
pub use reset::{ResetAction, ResetResult};

use kamerton_contracts::v1::{EngineRequest, RequestParseFailureClass};
use kamerton_host_runner::operation_error::OperationFailure;
use kamerton_runner_support::{
    ArtifactPublicationPlan, AuthenticatedInputs, MAXIMUM_REQUEST_BYTE_COUNT, RunnerInvocation,
};
use std::{ffi::OsString, fs::File, io::Read};

/// Runs one closed invocation, never writing a human-readable success to stdout.
#[must_use]
pub fn run_process(arguments: impl IntoIterator<Item = OsString>) -> u8 {
    run_process_with_source(arguments, None)
}

/// Runs the compiled executable with its build-owned source projection.
#[must_use]
pub fn run_process_with_source(
    arguments: impl IntoIterator<Item = OsString>,
    source: Option<kamerton_runner_support::SourceContext>,
) -> u8 {
    kamerton_runner_support::run_session_or_ordinary_invocation(
        arguments,
        source,
        ordinary_session::run,
        execute,
    )
}

fn execute(invocation: &RunnerInvocation) -> Result<u8, u8> {
    let file = File::open(invocation.request_path()).map_err(|_| 4)?;
    let mut bytes = Vec::new();
    file.take((MAXIMUM_REQUEST_BYTE_COUNT + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| 4)?;
    let document = kamerton_runner_support::parse_request_document(&bytes).map_err(|error| {
        match error.failure_class() {
            RequestParseFailureClass::IoOrFormat => 4,
            RequestParseFailureClass::UsageOrConfiguration => 2,
        }
    })?;
    let request = &document.request;
    if invocation.verb() != request.verb() {
        return Err(2);
    }
    let plan = ArtifactPublicationPlan::resolve(
        invocation.request_path(),
        invocation.report_path(),
        document.canonical_sha256.as_str(),
        request,
    )
    .map_err(|error| if error.invalid_request() { 2 } else { 4 })?;
    let result = admission::admit(request).and_then(|()| {
        resident_prediction::preflight(invocation, request)?;
        let roles = request
            .inputs()
            .iter()
            .map(|input| input.name())
            .collect::<Vec<_>>();
        let inputs =
            kamerton_host_runner::request_roles::forward_request::authenticate_captured_inputs(
                invocation.request_path(),
                request,
                &roles,
            )?;
        prepare(invocation, request, &inputs, &document.canonical_sha256)
    });
    match result {
        Ok(product) => publication::success(request, &document.canonical_sha256, &plan, product),
        Err(failure) => publication::failure(request, &document.canonical_sha256, &plan, failure),
    }
}

fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    request_sha256: &str,
) -> Result<publication::Product, OperationFailure> {
    if resident_prediction::handles(request) {
        return resident_prediction::prepare(request, inputs);
    }
    match request.verb() {
        "capabilities" => capabilities::prepare(invocation, request, request_sha256),
        "selftest" => selftest::prepare(request, request_sha256),
        "init" => initialization::prepare(request, inputs, request_sha256),
        "forward" | "backward" | "backward-from-cache" | "dump-activations" => {
            graph::prepare(invocation, request, inputs)
        }
        "apply-optimizer" | "train-step" | "train" | "reset-neurons" => {
            training::prepare(invocation, request, inputs, request_sha256)
        }
        "inspect" => Err(OperationFailure::unimplemented(
            "Public inspect is postponed for every engine by installed PROTOCOL",
        )),
        _ => Err(OperationFailure::usage(
            "ordinary operation denominator differs",
        )),
    }
}
