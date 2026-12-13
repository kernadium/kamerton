//! rust_burn request admission before any device binding or state provenance is exposed.

use super::initialization;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, RequestParseError, canonicalize_protocol_json,
    parse_json, request_schema::parse_request_envelope,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::request_roles::envelope::{
    validate_envelope, validate_inputs, validate_outputs,
};

pub(super) const MAXIMUM_REQUEST_BYTES: u64 = 16 * 1024 * 1024;
pub(super) const PROTOCOL: (&str, &str) = (ENGINE_PROTOCOL_CONTRACT_ID, "application/json");
pub(super) const OPTIMIZER_STATE: (&str, &str) =
    ("kamerton:optimizer_state:1.0", "application/json");
pub(super) const TENSORPACK: (&str, &str) = (
    kamerton_tensorpack::CONTRACT_ID,
    kamerton_tensorpack::MEDIA_TYPE,
);

pub(super) fn parse(bytes: &[u8]) -> Result<(EngineRequest, String), RequestParseError> {
    if bytes.is_empty() || bytes.len() as u64 > MAXIMUM_REQUEST_BYTES {
        return Err(RequestParseError::Format(
            "request extent is outside the bounded envelope",
        ));
    }
    let value = parse_json(bytes)?;
    let canonical = canonicalize_protocol_json(&value)
        .map_err(|_| RequestParseError::Format("request is outside the canonical JSON domain"))?;
    Ok((parse_request_envelope(value)?, sha256_hex(&canonical)))
}

pub(super) fn envelope(request: &EngineRequest) -> bool {
    validate_envelope(request).is_ok()
}

pub(super) fn declarations(request: &EngineRequest) -> bool {
    validate_inputs(request).is_ok() && validate_outputs(request).is_ok()
}

pub(super) fn admit_optimizer_workload_configuration(
    request: &EngineRequest,
    reason: &'static str,
) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = initialization::configuration(request)?;
    kamerton_host_runner::request_roles::envelope::require_optimizer_workload_loss(
        &configuration,
        reason,
        reason,
    )?;
    Ok(configuration)
}

pub(super) use kamerton_host_runner::request_roles::envelope::admit_exact_outputs;
