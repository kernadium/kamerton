//! Report-bound process adaptation for the rust_cubecl initialization composition.

use std::io::Cursor;

use kamerton_configuration::AuthenticatedInitializationInput;
use kamerton_contracts::v1::{
    EngineRequest, FAILED_EXIT_CODE, FAILED_STATUS, IO_OR_FORMAT_ERROR_EXIT_CODE,
    IO_OR_FORMAT_ERROR_STATUS, NON_FINITE_EXIT_CODE, NON_FINITE_STATUS, ProtocolError,
    SUCCESS_EXIT_CODE, USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE, USAGE_OR_CONFIGURATION_ERROR_STATUS,
};

use crate::engine::CubeClRuntimeRoute;

use super::{
    ArtifactPublicationPlan, ArtifactPublicationSource,
    artifact_authentication::AuthenticatedInputs,
    capability_admission::{self, CapabilityRequirement},
    initialization::{
        InitializationFailure, InitializationFailureClass, InitializationProduct, failure,
    },
    outcome_report::{self, ErrorOutcome},
    publish_artifacts,
};
use kamerton_runner_support::ProcessFailure;

/// Executes one admitted init request on its resolved runtime route and publishes its outcome.
pub(super) fn execute(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    authenticated: &AuthenticatedInputs,
    runtime_route: CubeClRuntimeRoute,
) -> Result<i32, ProcessFailure> {
    let input = match admit_input(request, authenticated) {
        Ok(input) => input,
        Err(refusal) => return publish_failure(request, request_sha256, plan, &refusal),
    };
    // Init's normal sampler relies on host strict scalar semantics; the same registered
    // predicate `capabilities` reports refuses here before any parameter is materialized.
    if let Err(failure) =
        capability_admission::admit(runtime_route, CapabilityRequirement::StrictScalar)
    {
        return super::verb_publication::publish_failure(
            request,
            request_sha256,
            plan,
            super::DispatchRoute::Initialize,
            failure,
        );
    }
    match prepare_on_route(runtime_route, request, &input) {
        Ok(product) => publish_success(request, request_sha256, plan, &product),
        Err(refusal) => publish_failure(request, request_sha256, plan, &refusal),
    }
}

fn admit_input(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
) -> Result<AuthenticatedInitializationInput, InitializationFailure> {
    let absent = || {
        failure(
            InitializationFailureClass::Input,
            "initialization input is absent",
        )
    };
    let bytes = authenticated
        .bytes("initialization_input")
        .ok_or_else(absent)?;
    let declared = request
        .inputs()
        .iter()
        .find(|input| input.name() == "initialization_input")
        .ok_or_else(absent)?;
    let byte_count = declared.byte_count().parse::<u64>().map_err(|_| absent())?;
    AuthenticatedInitializationInput::admit(bytes, byte_count, declared.sha256())
        .map_err(|error| InitializationFailure::input(&error))
}

fn prepare_on_route(
    runtime_route: CubeClRuntimeRoute,
    request: &EngineRequest,
    input: &AuthenticatedInitializationInput,
) -> Result<InitializationProduct, InitializationFailure> {
    super::runtime_adapter::run_initialization(
        runtime_route,
        |device| super::initialization::prepare(device, request, input),
        |message| failure(InitializationFailureClass::Failed, message),
        |message| failure(InitializationFailureClass::NotImplemented, message),
    )
}

fn publish_success(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    product: &InitializationProduct,
) -> Result<i32, ProcessFailure> {
    let mut members: Vec<(&str, &[u8])> = vec![
        ("initial_parameters", &product.initial_parameters),
        ("initialization_record", &product.initialization_record),
    ];
    if let Some(training) = &product.training {
        members.extend([
            (
                "initial_optimizer_state_tensorpack",
                training.initial_optimizer_state_tensorpack.as_slice(),
            ),
            (
                "initial_neuron_reset_ledger",
                training.initial_neuron_reset_ledger.as_slice(),
            ),
            (
                "initial_optimizer_state",
                training.initial_optimizer_state.as_slice(),
            ),
        ]);
    }
    let mut ordered = Vec::with_capacity(request.expected_outputs().len());
    for declaration in request.expected_outputs() {
        let (_, bytes) = members
            .iter()
            .find(|(name, _)| *name == declaration.name())
            .ok_or(ProcessFailure::IoOrFormat)?;
        ordered.push((declaration, Cursor::new(*bytes)));
    }
    let outputs = kamerton_runner_support::member_references(request, |role| {
        members
            .iter()
            .find(|(name, _)| *name == role)
            .map(|(_, bytes)| *bytes)
    })
    .map_err(|_| ProcessFailure::IoOrFormat)?
    .into_boxed_slice();
    let report = kamerton_runner_support::success_report(
        request,
        request_sha256,
        outputs,
        None,
        outcome_report::empty_provenance(),
    );
    let sources = ordered
        .iter_mut()
        .map(|(declaration, bytes)| ArtifactPublicationSource::new(declaration.name(), bytes))
        .collect();
    let _receipt =
        publish_artifacts(plan, &report, sources).map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(SUCCESS_EXIT_CODE)
}

fn publish_failure(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    refusal: &InitializationFailure,
) -> Result<i32, ProcessFailure> {
    let (status, exit_code, reason, reached_route) = match refusal.class() {
        InitializationFailureClass::Input => (
            IO_OR_FORMAT_ERROR_STATUS,
            IO_OR_FORMAT_ERROR_EXIT_CODE,
            "invalid_initialization_input",
            None,
        ),
        InitializationFailureClass::Authority => (
            USAGE_OR_CONFIGURATION_ERROR_STATUS,
            USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE,
            "invalid_request_or_configuration",
            None,
        ),
        InitializationFailureClass::Failed => (
            FAILED_STATUS,
            FAILED_EXIT_CODE,
            "initialization_failed_after_admission",
            None,
        ),
        InitializationFailureClass::NonFinite => {
            (NON_FINITE_STATUS, NON_FINITE_EXIT_CODE, "non_finite", None)
        }
        InitializationFailureClass::NotImplemented => (
            FAILED_STATUS,
            FAILED_EXIT_CODE,
            kamerton_contracts::v1::OPERATION_NOT_IMPLEMENTED_REASON_CODE,
            Some(super::DispatchRoute::Initialize.route_id(super::dispatch::ROUTE_ENGINE_ID)),
        ),
    };
    let error = ProtocolError::new(reason, refusal.message(), reached_route)
        .map_err(|_| ProcessFailure::IoOrFormat)?;
    let report = outcome_report::error_report(
        request,
        request_sha256,
        ErrorOutcome {
            status,
            exit_code,
            error,
            inputs: request.inputs().into(),
        },
    );
    let _receipt =
        publish_artifacts(plan, &report, Vec::new()).map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(exit_code)
}
