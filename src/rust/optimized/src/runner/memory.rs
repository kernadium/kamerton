//! Byte-only execution through optimized-owned route admission and ordinary compositions.

use kamerton_host_runner::operation_error::{OperationFailure, OperationFailureClass};
use kamerton_runner_support::memory::{
    MemoryOutput, MemoryRefusal, declared_outputs, memory_refusal,
};

/// Executes the optimized portable route from authenticated memory inputs.
///
/// No executable report or producer evidence is fabricated by a module host.
///
/// # Errors
/// Uses the ordinary protocol exit taxonomy for admission, artifact and numerical failures.
pub fn execute_in_memory(
    request: &[u8],
    inputs: &[(&str, &[u8])],
) -> Result<Vec<MemoryOutput>, MemoryRefusal> {
    let document = kamerton_runner_support::parse_process_request(request).map_err(|failure| {
        memory_refusal(i32::from(failure.exit_code()), "invalid protocol request")
    })?;
    let request = &document.request;
    super::admission::admit(request).map_err(refuse)?;
    if request.requested_execution().provider_id() != "project_owned_portable" {
        return Err(memory_refusal(
            2,
            "memory optimized entry requires the explicit portable provider",
        ));
    }
    let roles = request
        .inputs()
        .iter()
        .map(|input| input.name())
        .collect::<Vec<_>>();
    kamerton_host_runner::request_roles::forward_sequence::authenticate_memory_control(
        request, inputs,
    )
    .map_err(refuse)?;
    let policy = kamerton_host_runner::request_roles::forward_request::capture_policy(request)
        .map_err(|_| memory_refusal(4, "declared input authentication failed"))?;
    let inputs = kamerton_runner_support::authenticate_memory_inputs_with_policy(
        request, inputs, &roles, &policy,
    )
    .map_err(|_| memory_refusal(4, "declared input authentication failed"))?;
    let product = match request.verb() {
        "init" => super::initialization::prepare(request, &inputs, &document.canonical_sha256),
        "forward" | "backward" => super::graph::prepare_memory(request, &inputs),
        "train-step" | "train" => super::training::prepare_memory(request, &inputs),
        _ => return Err(memory_refusal(1, "memory optimized verb not offered")),
    }
    .map_err(refuse)?;
    match product {
        super::publication::Product::Ordinary { members, .. } => declared_outputs(request, members),
        super::publication::Product::Inline { report, .. } => Err(memory_refusal(
            report.exit_code(),
            "operation refused by optimized engine",
        )),
    }
}

/// Executes one versioned memory envelope through optimized engine code.
#[must_use]
pub fn execute_envelope(bytes: &[u8]) -> Vec<u8> {
    kamerton_runner_support::memory_envelope::execute_envelope(bytes, execute_in_memory)
}

pub(super) fn refuse(failure: OperationFailure) -> MemoryRefusal {
    let code = match failure.class {
        OperationFailureClass::Usage => 2,
        OperationFailureClass::Io => 4,
        OperationFailureClass::NonFinite => 3,
        OperationFailureClass::Failed | OperationFailureClass::Unimplemented => 1,
    };
    memory_refusal(code, failure.message)
}
