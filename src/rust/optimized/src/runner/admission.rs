//! Complete local route selection; ordinary host role laws are reused, never copied.

use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};
use kamerton_host_runner::{
    operation_error::OperationFailure,
    request_roles::{
        apply_request, backward_request, forward_request, reset_request,
        train_sequence::{self, TrainAdmissionSurface},
        train_step_request,
    },
};

pub(super) fn admit(request: &EngineRequest) -> Result<(), OperationFailure> {
    admit_for_surface(request, TrainAdmissionSurface::OneShot)
}

pub(super) fn admit_session(request: &EngineRequest) -> Result<(), OperationFailure> {
    admit_for_surface(request, TrainAdmissionSurface::Session)
}

fn admit_for_surface(
    request: &EngineRequest,
    surface: TrainAdmissionSurface,
) -> Result<(), OperationFailure> {
    if request.requests_fp16() {
        return Err(OperationFailure::usage(
            kamerton_contracts::v1::FP16_NOT_IN_TRAINING_RECIPE,
        ));
    }
    for validate in [
        kamerton_host_runner::request_roles::envelope::validate_envelope,
        kamerton_host_runner::request_roles::envelope::validate_inputs,
        kamerton_host_runner::request_roles::envelope::validate_outputs,
    ] {
        validate(request).map_err(OperationFailure::usage)?;
    }
    if request.contract_id() != ENGINE_PROTOCOL_CONTRACT_ID
        || request.allow_substitution()
        || !kamerton_runner_support::is_ordinary_verb(request.verb())
        || !crate::engine::admits_protocol(request.requested_execution())
    {
        return Err(OperationFailure::usage(
            "closed rust_optimized execution/verb identity differs",
        ));
    }
    admit_roles(request, surface)
}

fn admit_roles(
    request: &EngineRequest,
    surface: TrainAdmissionSurface,
) -> Result<(), OperationFailure> {
    match request.verb() {
        "forward" => forward_request::admit(request)
            .map(|_| ())
            .map_err(OperationFailure::usage),
        "backward" | "backward-from-cache" => backward_request::admit(request)
            .map(|_| ())
            .map_err(OperationFailure::usage),
        "train-step" => train_step_request::admit(request)
            .map(|_| ())
            .map_err(OperationFailure::usage),
        "train" => admit_train(request, surface),
        "apply-optimizer" => apply_request::admit(request)
            .map(|_| ())
            .map_err(OperationFailure::usage),
        "reset-neurons" => reset_request::admit(request)
            .map(|_| ())
            .map_err(OperationFailure::usage),
        "init" | "capabilities" | "selftest" => admit_auxiliary(request),
        _ => Ok(()),
    }
}

fn admit_train(
    request: &EngineRequest,
    surface: TrainAdmissionSurface,
) -> Result<(), OperationFailure> {
    train_sequence::admit_for_surface(request, surface)
        .map(|_| ())
        .map_err(OperationFailure::usage)
}

fn admit_auxiliary(request: &EngineRequest) -> Result<(), OperationFailure> {
    let empty = request
        .configuration()
        .object_members()
        .is_some_and(|members| members.is_empty());
    let validate = match request.verb() {
        "init" => kamerton_host_runner::request_roles::auxiliary::validate_initialize,
        "capabilities" => kamerton_host_runner::request_roles::auxiliary::validate_capabilities,
        _ => kamerton_host_runner::request_roles::auxiliary::validate_selftest,
    };
    validate(request, empty).map_err(OperationFailure::usage)
}
