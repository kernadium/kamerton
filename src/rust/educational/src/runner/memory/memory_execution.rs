//! Ordinary protocol execution entirely in memory, for hosts without files or processes.
//!
//! The request parse, envelope and dispatch admission, route preparation and every numerical
//! composition are the executable's own. Only two platform services differ:
//! declared inputs authenticate against caller-supplied bytes instead of files, and declared
//! outputs return to the caller instead of entering a create-once file publication. No report
//! or producer evidence is built here, because an embedding host such as WebAssembly cannot
//! authenticate its own executable bytes; the process route stays the only report producer.

use kamerton_contracts::v1::{
    EngineRequest, FAILED_EXIT_CODE, USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE,
};
use kamerton_runner_support::ProcessFailure;

use super::operation_error::OperationFailure;
use super::snapshot::snapshot_producer::ProducerEvidence;
use super::{DispatchRoute, DispatchSelection, dispatch};

pub use kamerton_runner_support::memory::{MemoryOutput, MemoryRefusal};
use kamerton_runner_support::memory::{declared_outputs, memory_refusal as refusal};

/// Executes one ordinary init, forward, backward or train-step request from bytes in memory.
///
/// `inputs` supplies every declared input role exactly once, by name. Outputs return in request
/// declaration order, byte for byte what the process route would publish.
///
/// # Errors
/// Returns the process route's exit classification: 2 or 4 for an unparsable request, as its
/// parser classifies it; 2 for an inadmissible envelope or route; 4 for inputs that do not
/// authenticate or an output set that differs from the declaration; the reached operation's own
/// class otherwise; and 1 for a verb this entry does not offer.
pub fn execute_in_memory(
    request: &[u8],
    inputs: &[(&str, &[u8])],
) -> Result<Vec<MemoryOutput>, MemoryRefusal> {
    let document = kamerton_runner_support::parse_process_request(request)
        .map_err(|failure| process_refusal(failure, "request bytes are not a protocol request"))?;
    let request = &document.request;
    super::request_semantics::validate_envelope(request).map_err(|_| {
        process_refusal(ProcessFailure::Usage, "request envelope is not admissible")
    })?;
    dispatch(request, |selection| {
        execute_selection(request, inputs, selection)
    })
    .map_err(|error| refusal(USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE, error.to_string()))?
}

fn execute_selection(
    request: &EngineRequest,
    inputs: &[(&str, &[u8])],
    selection: DispatchSelection,
) -> Result<Vec<MemoryOutput>, MemoryRefusal> {
    let capture_names = super::application::captured_roles(request, selection);
    kamerton_host_runner::request_roles::forward_sequence::authenticate_memory_control(
        request, inputs,
    )
    .map_err(|failure| operation_refusal(request, failure))?;
    let policy = kamerton_host_runner::request_roles::forward_request::capture_policy(request)
        .map_err(|_| {
            process_refusal(
                ProcessFailure::IoOrFormat,
                "supplied inputs differ from the declared inputs",
            )
        })?;
    let authenticated = kamerton_runner_support::authenticate_memory_inputs_with_policy(
        request,
        inputs,
        &capture_names,
        &policy,
    )
    .map_err(|_| {
        process_refusal(
            ProcessFailure::IoOrFormat,
            "supplied inputs differ from the declared inputs",
        )
    })?;
    let members = match selection.route() {
        DispatchRoute::Initialize => initialize(request, &authenticated)?,
        DispatchRoute::Forward if publishes_activation_cache(request) => {
            super::forward::cache_forward::prepare_members(
                request,
                &authenticated,
                selection.resolved_execution(),
                ProducerEvidence::Omitted,
            )
            .map_err(|failure| operation_refusal(request, failure))?
            .0
        }
        DispatchRoute::Forward => super::forward::forward_application::prepare(
            request,
            &authenticated,
            selection.resolved_execution(),
        )
        .map_err(|failure| operation_refusal(request, failure))?,
        DispatchRoute::Backward => {
            super::backward::backward_application::prepare_members(
                request,
                &authenticated,
                ProducerEvidence::Omitted,
            )
            .map_err(|failure| operation_refusal(request, failure))?
            .0
        }
        DispatchRoute::TrainStep => super::training::training_application::execute_step(
            request,
            &authenticated,
            &mut None,
            ProducerEvidence::Omitted,
        )
        .map_err(|failure| operation_refusal(request, failure))?
        .0
        .into_members(),
        DispatchRoute::Train => {
            super::training::train_application::prepare_result(request, &authenticated, &mut None)
                .map_err(|failure| operation_refusal(request, failure))?
                .final_step
                .into_final_members()
        }
        route => {
            return Err(refusal(
                FAILED_EXIT_CODE,
                format!("{} is not offered by the in-memory entry", route.verb()),
            ));
        }
    };
    declared_outputs(request, members)
}

fn initialize(
    request: &EngineRequest,
    authenticated: &super::artifact_authentication::AuthenticatedInputs,
) -> Result<Vec<(&'static str, Vec<u8>)>, MemoryRefusal> {
    let product =
        super::initialization::initialization_application::prepare(request, authenticated)
            .map_err(|failure| process_refusal(failure, "initialization input is not admissible"))?
            .map_err(|failure| {
                let (_, exit_code, _) =
                    super::initialization::initialization_application::failure_classification(
                        failure.class(),
                    );
                refusal(exit_code, failure.message())
            })?;
    Ok(super::initialization::initialization_application::members(
        product,
    ))
}

fn publishes_activation_cache(request: &EngineRequest) -> bool {
    super::forward::forward_request::admit(request).is_ok_and(|admission| admission.has_cache)
}

fn operation_refusal(request: &EngineRequest, failure: OperationFailure) -> MemoryRefusal {
    let (_, exit_code, _, _) =
        super::publication::verb_publication::failure_classification(request, &failure.class);
    refusal(exit_code, failure.message)
}

pub(super) fn operation_refusal_for_session(failure: OperationFailure) -> MemoryRefusal {
    use super::operation_error::OperationFailureClass;
    let code = match failure.class {
        OperationFailureClass::Usage => 2,
        OperationFailureClass::Io => 4,
        OperationFailureClass::NonFinite => 3,
        OperationFailureClass::Failed | OperationFailureClass::Unimplemented => 1,
    };
    refusal(code, failure.message)
}

fn process_refusal(failure: ProcessFailure, message: &str) -> MemoryRefusal {
    refusal(i32::from(failure.exit_code()), message)
}
