//! Report-bound process adaptation for the rust_educational initialization composition.

use kamerton_contracts::v1::{
    CAPABILITY_REFUSED_EXIT_CODE, CapabilityRefusal, EngineReport, EngineRequest, FAILED_EXIT_CODE,
    FAILED_STATUS, IO_OR_FORMAT_ERROR_EXIT_CODE, IO_OR_FORMAT_ERROR_STATUS, NON_FINITE_EXIT_CODE,
    NON_FINITE_STATUS, ProtocolError, USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE,
    USAGE_OR_CONFIGURATION_ERROR_STATUS,
};

use super::super::{
    ArtifactPublicationPlan, artifact_authentication::AuthenticatedInputs,
    capability::capability_result, publication::verb_publication::empty_provenance,
    publish_artifacts,
};
use super::InitializationFailureClass;
use kamerton_runner_support::ProcessFailure;

pub(in crate::runner) fn execute(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    authenticated: &AuthenticatedInputs,
) -> Result<i32, ProcessFailure> {
    let product = match prepare(request, authenticated)? {
        Ok(product) => product,
        Err(error) => {
            let (report, code) = failure_report(request, request_sha256, &error)?;
            let _receipt = publish_artifacts(plan, &report, Vec::new())
                .map_err(|_| ProcessFailure::IoOrFormat)?;
            return Ok(code);
        }
    };
    publish_success(request, request_sha256, plan, product)
}

/// Admits the seed and constructs initialization artifacts without publication.
pub(in crate::runner) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
) -> Result<Result<super::InitializationProduct, super::InitializationFailure>, ProcessFailure> {
    let input_bytes = authenticated
        .bytes("initialization_input")
        .ok_or(ProcessFailure::IoOrFormat)?;
    let input = request
        .inputs()
        .iter()
        .find(|input| input.name() == "initialization_input")
        .ok_or(ProcessFailure::IoOrFormat)?;
    let initialization_input = crate::configuration::AuthenticatedInitializationInput::admit(
        input_bytes,
        input
            .byte_count()
            .parse()
            .map_err(|_| ProcessFailure::IoOrFormat)?,
        input.sha256(),
    )
    .map_err(super::InitializationFailure::input);
    Ok(initialization_input.and_then(|input| {
        super::prepare(request.configuration(), &input, request.expected_outputs())
    }))
}

/// Returns initialization artifacts in their ordinary declaration order.
pub(in crate::runner) fn members(
    product: super::InitializationProduct,
) -> Vec<(&'static str, Vec<u8>)> {
    let mut members = vec![
        ("initial_parameters", product.initial_parameters),
        ("initialization_record", product.initialization_record),
    ];
    if let Some(training) = product.training {
        members.extend([
            (
                "initial_optimizer_state_tensorpack",
                training.initial_optimizer_state_tensorpack,
            ),
            (
                "initial_neuron_reset_ledger",
                training.initial_neuron_reset_ledger,
            ),
            ("initial_optimizer_state", training.initial_optimizer_state),
        ]);
    }
    members
}

fn publish_success(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    product: super::InitializationProduct,
) -> Result<i32, ProcessFailure> {
    super::super::publication::verb_publication::publish_success(
        request,
        request_sha256,
        plan,
        members(product),
        empty_provenance(),
    )
}

fn failure_report(
    request: &EngineRequest,
    request_sha256: &str,
    failure: &super::InitializationFailure,
) -> Result<(EngineReport, i32), ProcessFailure> {
    if failure.class() == InitializationFailureClass::CapabilityRefused {
        return capability_failure_report(request, request_sha256, failure);
    }
    let (status, code, reason) = failure_classification(failure.class());
    let error = ProtocolError::new(reason, failure.message(), None)
        .map_err(|_| ProcessFailure::IoOrFormat)?;
    let report = super::super::publication::verb_publication::failure_report(
        request,
        request_sha256,
        status,
        code,
        error,
        empty_provenance(),
    );
    Ok((report, code))
}

fn capability_failure_report(
    request: &EngineRequest,
    request_sha256: &str,
    failure: &super::InitializationFailure,
) -> Result<(EngineReport, i32), ProcessFailure> {
    let registry = capability_result::registry().map_err(|_| ProcessFailure::IoOrFormat)?;
    let refusal = CapabilityRefusal::new(
        "strict_scalar_semantics_not_supported",
        failure.message(),
        "rust_educational.cpu_scalar.project_owned_scalar.\
         execution_environment_strict_scalar_semantics",
        false,
        &registry,
    )
    .map_err(|_| ProcessFailure::IoOrFormat)?;
    let report = kamerton_runner_support::capability_refusal_report(
        request,
        request_sha256,
        refusal,
        empty_provenance(),
    );
    Ok((report, CAPABILITY_REFUSED_EXIT_CODE))
}

/// Maps reached initialization failures to the ordinary protocol classification.
pub(in crate::runner) const fn failure_classification(
    class: InitializationFailureClass,
) -> (&'static str, i32, &'static str) {
    match class {
        InitializationFailureClass::Input => (
            IO_OR_FORMAT_ERROR_STATUS,
            IO_OR_FORMAT_ERROR_EXIT_CODE,
            "invalid_initialization_input",
        ),
        InitializationFailureClass::Authority => (
            USAGE_OR_CONFIGURATION_ERROR_STATUS,
            USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE,
            "invalid_request_or_configuration",
        ),
        InitializationFailureClass::Failed => (
            FAILED_STATUS,
            FAILED_EXIT_CODE,
            "initialization_failed_after_admission",
        ),
        InitializationFailureClass::NonFinite => {
            (NON_FINITE_STATUS, NON_FINITE_EXIT_CODE, "non_finite")
        }
        InitializationFailureClass::CapabilityRefused => (
            kamerton_contracts::v1::CAPABILITY_REFUSED_STATUS,
            CAPABILITY_REFUSED_EXIT_CODE,
            "strict_scalar_semantics_not_supported",
        ),
    }
}
