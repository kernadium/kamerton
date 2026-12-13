//! Closed ordinary-forward admission over the complete current configuration.
//!
//! A forward may also carry a later-generation producer report, a target together with its loss
//! output and configured loss, and a request to retain its forward cache.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::request_roles::{RequestDispatchError, forward_request as shared};

use super::operation_failure::OperationFailure;

/// One admitted forward request.
pub(super) struct SingleForwardAdmission {
    pub(super) configuration: AdmittedConfiguration,
    pub(super) has_loss: bool,
    /// Whether the request declares the `activation_cache` output.
    pub(super) has_cache: bool,
    /// The first recognized role this executable does not serve yet.
    pub(super) unserved_role: Option<&'static str>,
}

/// The ordinary caller must handle both admitted forward lifetimes explicitly.
pub(super) enum ForwardAdmission {
    Single(SingleForwardAdmission),
    Sequence(AdmittedConfiguration),
}

/// Admits the closed forward shape or returns a static usage reason.
pub(super) fn admit(request: &EngineRequest) -> Result<ForwardAdmission, &'static str> {
    match shared::admit(request) {
        Ok(shared::ForwardAdmission::Sequence(configuration)) => {
            Ok(ForwardAdmission::Sequence(configuration))
        }
        Ok(shared::ForwardAdmission::Single(single)) => {
            Ok(ForwardAdmission::Single(SingleForwardAdmission {
                configuration: single.configuration,
                has_loss: single.has_loss,
                has_cache: single.has_cache,
                unserved_role: None,
            }))
        }
        Err(RequestDispatchError::InvalidForwardRequest(reason)) => Err(reason),
        Err(_) => Err("invalid forward request"),
    }
}

/// Refuses a forward whose declared roles contradict each other, before any input file is read.
///
/// The shared input capture that runs next admits the same roles again, but it can only report a
/// contradiction as an input failure, without a report. Refused here, the request gets a usage
/// report that names the contradiction.
pub(super) fn preflight(request: &EngineRequest) -> Result<(), OperationFailure> {
    admit(request).map(|_| ()).map_err(OperationFailure::usage)
}

#[cfg(test)]
#[path = "when_forward_roles_are_admitted_tests.rs"]
mod when_forward_roles_are_admitted_tests;
