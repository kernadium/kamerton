//! Private semantic admission for a parsed request envelope.

use super::{DispatchRoute, RequestDispatchError};
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::request_roles::auxiliary::{
    validate_capabilities, validate_initialize, validate_selftest,
};
pub(super) use kamerton_host_runner::request_roles::envelope::validate_envelope;
use kamerton_host_runner::request_roles::envelope::{validate_inputs, validate_outputs};
use kamerton_host_runner::request_roles::train_sequence::{self, TrainAdmissionSurface};

pub(super) fn validate_request(
    request: &EngineRequest,
    route: DispatchRoute,
) -> Result<(), RequestDispatchError> {
    validate_for_surface(request, route, TrainAdmissionSurface::OneShot)
}

pub(super) fn validate_session_request(
    request: &EngineRequest,
    route: DispatchRoute,
) -> Result<(), RequestDispatchError> {
    validate_for_surface(request, route, TrainAdmissionSurface::Session)
}

fn validate_for_surface(
    request: &EngineRequest,
    route: DispatchRoute,
    surface: TrainAdmissionSurface,
) -> Result<(), RequestDispatchError> {
    validate_envelope(request)?;
    if request.allow_substitution() {
        return Err(RequestDispatchError::SubstitutionNotAllowed);
    }
    validate_inputs(request)?;
    let configuration_is_empty = request
        .configuration()
        .object_members()
        .is_some_and(|members| members.is_empty());
    validate_operation_shape(request, route, configuration_is_empty, surface)?;
    validate_outputs(request)
}

fn validate_operation_shape(
    request: &EngineRequest,
    route: DispatchRoute,
    configuration_is_empty: bool,
    surface: TrainAdmissionSurface,
) -> Result<(), RequestDispatchError> {
    if request.requests_fp16() {
        return Err(RequestDispatchError::Fp16NotInTrainingRecipe);
    }
    validate_admitted_operation_shape(request, route, configuration_is_empty, surface)
}

fn validate_admitted_operation_shape(
    request: &EngineRequest,
    route: DispatchRoute,
    configuration_is_empty: bool,
    surface: TrainAdmissionSurface,
) -> Result<(), RequestDispatchError> {
    match route {
        DispatchRoute::Capabilities => validate_capabilities(request, configuration_is_empty),
        DispatchRoute::Initialize => validate_initialize(request, configuration_is_empty),
        DispatchRoute::Forward => super::forward::forward_request::admit_any(request).map(|_| ()),
        DispatchRoute::Backward => super::backward::backward_request::admit(request).map(|_| ()),
        DispatchRoute::ResetNeurons => super::reset::reset_request::admit(request).map(|_| ()),
        DispatchRoute::TrainStep => super::training::training_request::admit(request).map(|_| ()),
        DispatchRoute::Train => validate_train_shape(request, surface),
        DispatchRoute::ApplyOptimizer => {
            super::optimizer::apply_request::admit(request).map(|_| ())
        }
        _ => validate_remaining_shape(request, route, configuration_is_empty),
    }
}

fn validate_train_shape(
    request: &EngineRequest,
    surface: TrainAdmissionSurface,
) -> Result<(), RequestDispatchError> {
    train_sequence::admit_for_surface(request, surface).map(|_| ())
}

fn validate_remaining_shape(
    request: &EngineRequest,
    route: DispatchRoute,
    configuration_is_empty: bool,
) -> Result<(), RequestDispatchError> {
    if route == DispatchRoute::Selftest {
        validate_selftest(request, configuration_is_empty)
    } else {
        Ok(())
    }
}
