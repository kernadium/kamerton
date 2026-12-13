//! Closed ordinary backward admission; no cache or later-state authority is inferred.
//!
//! A `parameter_state_report` is admitted for generation adoption, which `parameter_state` decides
//! after authentication. The diagnostic-capture variant is a recognized role whose protocol
//! authority is not active in this executable; it is reported, never ignored.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::request_roles::{RequestDispatchError, backward_request as shared};

/// One admitted backward request.
pub(super) struct BackwardAdmission {
    pub(super) configuration: AdmittedConfiguration,
    /// The first recognized role this executable does not serve yet.
    pub(super) unserved_role: Option<&'static str>,
}

/// Admits the closed backward shape or returns a static usage reason.
pub(super) fn admit(request: &EngineRequest) -> Result<BackwardAdmission, &'static str> {
    match shared::admit(request) {
        Ok(admission) => Ok(BackwardAdmission {
            configuration: admission.configuration,
            unserved_role: admission
                .unactivated_variant
                .then_some("diagnostic_capture"),
        }),
        Err(RequestDispatchError::InvalidBackwardRequest(reason)) => Err(reason),
        Err(_) => Err("invalid backward request"),
    }
}
