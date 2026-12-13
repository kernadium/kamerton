//! Family-owned closed ordinary request admission; engine dispatch remains local.

use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::request_roles::{RequestDispatchError, forward_request};

pub(in crate::runner) use forward_request::{ForwardAdmission, admit as admit_any};

pub(in crate::runner) fn admit(
    request: &EngineRequest,
) -> Result<forward_request::SingleForwardAdmission, RequestDispatchError> {
    forward_request::admit(request)?.require_single()
}
