//! Private semantic admission for a parsed rust_cubecl request envelope.
//!
//! Envelope, input, output, and auxiliary shape rules delegate to `kamerton_host_runner`. Only the
//! forward-sequence pre-admission rule and configuration/execution join sit beside local routes.

pub(super) use kamerton_configuration::admit_request_configuration as admit_configuration;
use kamerton_configuration::{AdmittedConfiguration, INITIALIZATION_CONTRACT_ID};
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};
use kamerton_host_runner::request_roles::auxiliary::{
    validate_capabilities, validate_initialize, validate_selftest,
};
pub(super) use kamerton_host_runner::request_roles::envelope::validate_envelope;
use kamerton_host_runner::request_roles::envelope::{validate_inputs, validate_outputs};
use kamerton_host_runner::request_roles::train_sequence::TrainAdmissionSurface;

use super::{DispatchRoute, RequestDispatchError};

const JSON: &str = "application/json";
pub(super) const INITIALIZATION: (&str, &str) = (INITIALIZATION_CONTRACT_ID, JSON);
pub(super) const OPTIMIZER_STATE: (&str, &str) = ("kamerton:optimizer_state:1.0", JSON);
pub(super) const PROTOCOL: (&str, &str) = (ENGINE_PROTOCOL_CONTRACT_ID, JSON);
pub(super) const TENSORPACK: (&str, &str) = (
    kamerton_tensorpack::CONTRACT_ID,
    kamerton_tensorpack::MEDIA_TYPE,
);

pub(super) fn admit_optimizer_with_workload_configuration(
    request: &EngineRequest,
    missing_optimizer: &'static str,
    missing_workload: &'static str,
) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = admit_configuration(request)?;
    kamerton_host_runner::request_roles::envelope::require_optimizer_workload_loss(
        &configuration,
        missing_optimizer,
        missing_workload,
    )?;
    Ok(configuration)
}

pub(super) use kamerton_host_runner::request_roles::envelope::admit_exact_outputs;

pub(super) fn validate_for_surface(
    request: &EngineRequest,
    route: DispatchRoute,
    surface: TrainAdmissionSurface,
) -> Result<(), RequestDispatchError> {
    validate_envelope(request)?;
    if request.requests_fp16() {
        return Err(RequestDispatchError::Fp16NotInTrainingRecipe);
    }
    if request.allow_substitution() {
        return Err(RequestDispatchError::SubstitutionNotAllowed);
    }
    validate_inputs(request)?;
    if route == DispatchRoute::Forward
        && kamerton_host_runner::request_roles::forward_sequence::is_sequence(request)
    {
        super::forward_request::admit(request)
            .map_err(RequestDispatchError::InvalidForwardRequest)?;
    }
    if route == DispatchRoute::Train {
        super::train_request::admit_for_surface(request, surface)?;
    }
    let configuration_is_empty = request
        .configuration()
        .object_members()
        .is_some_and(<[_]>::is_empty);
    match route {
        DispatchRoute::Capabilities => validate_capabilities(request, configuration_is_empty)?,
        DispatchRoute::Initialize => validate_initialize(request, configuration_is_empty)?,
        DispatchRoute::Selftest => validate_selftest(request, configuration_is_empty)?,
        _ => {}
    }
    validate_outputs(request)
}
