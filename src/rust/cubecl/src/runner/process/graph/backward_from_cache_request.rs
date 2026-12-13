//! Closed `backward-from-cache` admission (PROTOCOL-001
//! `phase_payload_bindings.backward-from-cache`).
//!
//! The configuration is complete with a workload and loss. The cache, its forward producer report,
//! the parameters and the target are required exactly once; `diagnostic_capture_selection` is a
//! recognized role whose capture is not active in this executable and is reported, never ignored.
//! Exactly `backward_output` and `gradient_snapshot` publish, plus `diagnostic_capture` exactly
//! when its selection is supplied.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;

use super::request_semantics::{self, PROTOCOL, TENSORPACK};

/// Required input roles with their exact contract and media type.
const INPUTS: [(&str, (&str, &str)); 4] = [
    ("activation_cache", TENSORPACK),
    ("activation_cache_report", PROTOCOL),
    ("parameters", TENSORPACK),
    ("target", TENSORPACK),
];
/// The optional role, recognized but not served.
const OPTIONAL_INPUT: (&str, (&str, &str)) = ("diagnostic_capture_selection", PROTOCOL);
/// The two mandatory outputs and the conditional capture.
const OUTPUTS: [(&str, (&str, &str)); 2] = [
    ("backward_output", TENSORPACK),
    ("gradient_snapshot", TENSORPACK),
];
const CONDITIONAL_OUTPUT: (&str, (&str, &str)) = ("diagnostic_capture", TENSORPACK);

/// One admitted backward-from-cache request.
pub(super) struct BackwardFromCacheAdmission {
    pub(super) configuration: AdmittedConfiguration,
    /// The recognized role this executable does not serve yet.
    pub(super) unserved_role: Option<&'static str>,
}

/// Admits the closed backward-from-cache shape or returns a static usage reason.
pub(super) fn admit(request: &EngineRequest) -> Result<BackwardFromCacheAdmission, &'static str> {
    let configuration = request_semantics::admit_configuration(request)?;
    if configuration
        .workload_configuration()
        .and_then(|workload| workload.loss_identity())
        .is_none()
    {
        return Err("backward-from-cache requires a nonnull workload and loss");
    }
    let count = |role: &str| {
        request
            .inputs()
            .iter()
            .filter(|input| input.name() == role)
            .count()
    };
    for input in request.inputs() {
        let (_, identity) = INPUTS
            .iter()
            .chain([&OPTIONAL_INPUT])
            .find(|(role, _)| *role == input.name())
            .ok_or("backward-from-cache input role is not recognized")?;
        if (input.contract_id(), input.media_type()) != *identity {
            return Err("backward-from-cache input contract or media type differs");
        }
    }
    if INPUTS.iter().any(|(role, _)| count(role) != 1) {
        return Err("every backward-from-cache input role is required exactly once");
    }
    let selected = count(OPTIONAL_INPUT.0) == 1;
    let mut expected = OUTPUTS.to_vec();
    if selected {
        expected.push(CONDITIONAL_OUTPUT);
    }
    request_semantics::admit_exact_outputs(
        request,
        &expected,
        "backward-from-cache publishes exactly its two outputs, plus a selected capture",
    )?;
    Ok(BackwardFromCacheAdmission {
        configuration,
        unserved_role: selected.then_some(OPTIONAL_INPUT.0),
    })
}
