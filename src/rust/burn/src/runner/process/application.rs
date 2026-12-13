//! One shell-free invocation, authenticated input set, and report-last publication.

use super::{admission, execution, initialization, outcome};
use kamerton_contracts::v1::RequestParseFailureClass;
use kamerton_runner_support::{
    ArtifactPublicationPlan, AuthenticatedInputs, RunnerInvocation, authenticate_inputs,
};
use std::{ffi::OsString, fs::File, io::Read};

/// Runs one ordinary rust_burn request without fallback; native admission explicitly queries its device.
///
/// Returns the protocol exit classification. Reports use create-once publication and stdout is
/// left empty. This source entry point is not an engine registration or capability attestation.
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
        super::ordinary_session::run,
        execute,
    )
}

fn execute(invocation: &RunnerInvocation) -> Result<u8, u8> {
    let (request, digest) = read_request(invocation)?;
    if invocation.verb() != request.verb() || !admission::envelope(&request) {
        return Err(2);
    }
    let plan = ArtifactPublicationPlan::resolve(
        invocation.request_path(),
        invocation.report_path(),
        digest.as_str(),
        &request,
    )
    .map_err(|error| if error.invalid_request() { 2 } else { 4 })?;
    if request.requests_fp16() {
        return outcome::failure(
            &request,
            &digest,
            &plan,
            true,
            kamerton_contracts::v1::FP16_NOT_IN_TRAINING_RECIPE,
        );
    }
    if request.allow_substitution()
        || !admission::declarations(&request)
        || !kamerton_runner_support::is_ordinary_verb(request.verb())
        || !execution::offered(request.requested_execution())
    {
        return outcome::failure(
            &request,
            &digest,
            &plan,
            true,
            "request does not select an offered rust_burn route",
        );
    }
    #[cfg(feature = "cpu")]
    super::cpu_workers::start_for_route(request.requested_execution());
    // Before the ROCm device starts; an unusable named store is a configuration error there.
    #[cfg(feature = "rocm")]
    if let Err(refusal) = super::tuning_root::keep_route_tuning_choices_in_declared_root(
        request.requested_execution(),
    ) {
        eprintln!("rust_burn: {refusal}");
        return Err(kamerton_runner_support::ProcessFailure::Usage.exit_code());
    }
    dispatch(invocation, &request, &digest, &plan)
}

fn dispatch(
    invocation: &RunnerInvocation,
    request: &kamerton_contracts::v1::EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    if request.verb() == "capabilities" {
        return super::capability_application::execute(request, digest, plan, invocation);
    }
    if let Some(result) = dispatch_graph(invocation, request, digest, plan) {
        return result;
    }
    if request.verb() == "reset-neurons" {
        return super::reset::execute(invocation, request, digest, plan);
    }
    #[cfg(any(feature = "cpu", feature = "rocm", test))]
    if request.verb() == "selftest" {
        return super::selftest_application::execute(invocation, request, digest, plan);
    }
    let _authenticated =
        authenticate_inputs(invocation.request_path(), request, &[]).map_err(|_| 4_u8)?;
    outcome::failure(
        request,
        digest,
        plan,
        false,
        "this rust_burn operation has no ordinary implementation yet",
    )
}

fn read_request(
    invocation: &RunnerInvocation,
) -> Result<(kamerton_contracts::v1::EngineRequest, String), u8> {
    let file = File::open(invocation.request_path()).map_err(|_| 4_u8)?;
    let mut bytes = Vec::new();
    file.take(admission::MAXIMUM_REQUEST_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| 4_u8)?;
    admission::parse(&bytes).map_err(|error| match error.failure_class() {
        RequestParseFailureClass::IoOrFormat => 4,
        RequestParseFailureClass::UsageOrConfiguration => 2,
    })
}

pub(super) fn capture_declared_inputs(
    invocation: &RunnerInvocation,
    request: &kamerton_contracts::v1::EngineRequest,
) -> Result<AuthenticatedInputs, u8> {
    let roles = request
        .inputs()
        .iter()
        .map(|input| input.name())
        .collect::<Vec<_>>();
    kamerton_host_runner::request_roles::forward_request::authenticate_captured_inputs(
        invocation.request_path(),
        request,
        &roles,
    )
    .map_err(|_| 4_u8)
}

/// Admits request configuration and authenticates every declared input artifact.
pub(super) fn admit_and_capture<T>(
    invocation: &RunnerInvocation,
    request: &kamerton_contracts::v1::EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    admitted: Result<T, &'static str>,
) -> Result<(T, AuthenticatedInputs), u8> {
    let configuration = outcome::admitted_configuration(request, digest, plan, admitted)?;
    let authenticated = capture_declared_inputs(invocation, request)?;
    Ok((configuration, authenticated))
}

/// Admits request configuration and inputs while refusing unsupported diagnostic capture.
pub(super) fn admit_without_diagnostic_capture<T>(
    invocation: &RunnerInvocation,
    request: &kamerton_contracts::v1::EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
    admitted: Result<T, &'static str>,
    diagnostic_refusal: &str,
) -> Result<(T, AuthenticatedInputs), u8> {
    let captured = admit_and_capture(invocation, request, digest, plan, admitted)?;
    if request
        .inputs()
        .iter()
        .any(|input| input.name() == "diagnostic_capture_selection")
    {
        return Err(
            outcome::failure(request, digest, plan, false, diagnostic_refusal)
                .unwrap_or_else(|code| code),
        );
    }
    Ok(captured)
}

fn execute_init(
    invocation: &RunnerInvocation,
    request: &kamerton_contracts::v1::EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    let configuration =
        outcome::admitted_configuration(request, digest, plan, initialization::admit(request))?;
    let authenticated = authenticate_inputs(
        invocation.request_path(),
        request,
        &["initialization_input"],
    )
    .map_err(|_| 4_u8)?;
    initialization::execute(request, digest, plan, &authenticated, &configuration)
}
fn dispatch_graph(
    invocation: &RunnerInvocation,
    request: &kamerton_contracts::v1::EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Option<Result<u8, u8>> {
    Some(match request.verb() {
        "init" => execute_init(invocation, request, digest, plan),
        "forward" | "backward" => {
            super::graph_operation::execute(invocation, request, digest, plan)
        }
        "backward-from-cache" => {
            super::backward_from_cache::execute(invocation, request, digest, plan)
        }
        "dump-activations" => super::dump_activations::execute(invocation, request, digest, plan),
        "train-step" => super::train_step::execute(invocation, request, digest, plan),
        "apply-optimizer" => super::apply_optimizer::execute(invocation, request, digest, plan),
        "train" => super::train::execute(invocation, request, digest, plan),
        _ => return None,
    })
}
