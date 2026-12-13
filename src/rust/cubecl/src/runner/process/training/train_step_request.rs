//! Closed `train-step` admission (PROTOCOL-001 `phase_payload_bindings.train-step`).
//!
//! The configuration is complete, with a nonnull optimizer and a workload with a loss. The three
//! optional roles are recognized and reported unserved, never ignored, and `diagnostic_capture`
//! is declared exactly when its selection is supplied.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;

use super::request_semantics::{self, INITIALIZATION, OPTIMIZER_STATE, PROTOCOL, TENSORPACK};

/// Required input roles with their exact contract and media type.
const INPUTS: [(&str, (&str, &str)); 8] = [
    ("freeze_selection", PROTOCOL),
    ("initialization_record", INITIALIZATION),
    ("input", TENSORPACK),
    ("optimizer_state", OPTIMIZER_STATE),
    ("optimizer_state_tensorpack", TENSORPACK),
    ("parameters", TENSORPACK),
    ("neuron_reset_ledger", OPTIMIZER_STATE),
    ("target", TENSORPACK),
];
/// Optional roles this executable recognizes but does not serve yet.
const OPTIONAL_INPUTS: [(&str, (&str, &str)); 3] = [
    ("diagnostic_capture_selection", PROTOCOL),
    ("last_reset_event", PROTOCOL),
    ("parameter_state_report", PROTOCOL),
];
/// The seven mandatory outputs, published as one transaction.
const OUTPUTS: [(&str, (&str, &str)); 7] = [
    ("backward_output", TENSORPACK),
    ("gradient_snapshot", TENSORPACK),
    ("next_optimizer_state", OPTIMIZER_STATE),
    ("next_optimizer_state_tensorpack", TENSORPACK),
    ("next_parameters", TENSORPACK),
    ("next_neuron_reset_ledger", OPTIMIZER_STATE),
    ("output", TENSORPACK),
];
/// Declared exactly when `diagnostic_capture_selection` is supplied.
const CONDITIONAL_OUTPUT: (&str, (&str, &str)) = ("diagnostic_capture", TENSORPACK);

/// One admitted train-step request.
pub(super) struct TrainStepAdmission {
    pub(super) configuration: AdmittedConfiguration,
    /// The first recognized optional role this executable does not serve yet.
    pub(super) unserved_role: Option<&'static str>,
}

/// Admits the closed train-step shape or returns a static usage reason.
pub(super) fn admit(request: &EngineRequest) -> Result<TrainStepAdmission, &'static str> {
    let configuration = request_semantics::admit_optimizer_with_workload_configuration(
        request,
        "train-step requires a nonnull optimizer configuration",
        "train-step requires a nonnull workload and loss",
    )?;
    let unserved_role = admit_inputs(request)?;
    admit_outputs(request)?;
    Ok(TrainStepAdmission {
        configuration,
        unserved_role,
    })
}

/// Returns the first supplied optional role; every role is known and occurs at most once.
fn admit_inputs(request: &EngineRequest) -> Result<Option<&'static str>, &'static str> {
    let count = |role: &str| {
        request
            .inputs()
            .iter()
            .filter(|input| input.name() == role)
            .count()
    };
    let mut unserved_role = None;
    for input in request.inputs() {
        let (role, identity) = INPUTS
            .iter()
            .chain(&OPTIONAL_INPUTS)
            .find(|(role, _)| *role == input.name())
            .ok_or("train-step input role is not recognized")?;
        if (input.contract_id(), input.media_type()) != *identity {
            return Err("train-step input contract or media type differs");
        }
        if count(role) != 1 {
            return Err("every train-step input role occurs at most once");
        }
        if *role == "diagnostic_capture_selection" {
            unserved_role = Some(*role);
        }
    }
    if INPUTS.iter().any(|(role, _)| count(role) != 1) {
        return Err("every mandatory train-step input role is required exactly once");
    }
    if count("last_reset_event") != 0 && count("parameter_state_report") == 0 {
        return Err("last_reset_event requires parameter_state_report");
    }
    Ok(unserved_role)
}

fn admit_outputs(request: &EngineRequest) -> Result<(), &'static str> {
    let selected = request
        .inputs()
        .iter()
        .any(|input| input.name() == "diagnostic_capture_selection");
    let mut expected = OUTPUTS.to_vec();
    if selected {
        expected.push(CONDITIONAL_OUTPUT);
    }
    request_semantics::admit_exact_outputs(
        request,
        &expected,
        "train-step publishes exactly its seven outputs, plus a selected capture",
    )
}
