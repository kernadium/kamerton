//! Closed `apply-optimizer` admission (PROTOCOL-001 `phase_payload_bindings.apply-optimizer`).
//!
//! The configuration is complete and carries the originating workload, which apply-optimizer only
//! compares with its gradient producer's configuration (NAMESPACE-001); no batch is
//! constructed, consumed or executed. `last_reset_event` is the optional state-lineage role, bound
//! after the state loads (PROTOCOL-001 `state_lineage_inputs`).

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;

use super::request_semantics::{self, INITIALIZATION, OPTIMIZER_STATE, PROTOCOL, TENSORPACK};

/// Required input roles with their exact contract and media type.
const INPUTS: [(&str, (&str, &str)); 8] = [
    ("freeze_selection", PROTOCOL),
    ("gradient_snapshot", TENSORPACK),
    ("gradient_snapshot_report", PROTOCOL),
    ("initialization_record", INITIALIZATION),
    ("optimizer_state", OPTIMIZER_STATE),
    ("optimizer_state_tensorpack", TENSORPACK),
    ("parameters", TENSORPACK),
    ("neuron_reset_ledger", OPTIMIZER_STATE),
];
/// The one optional role: the last reset event of a state whose ledger has entries.
const OPTIONAL_INPUT: (&str, (&str, &str)) = ("last_reset_event", PROTOCOL);
/// The four mutually bound next-state outputs, published as one transaction.
pub(super) const OUTPUTS: [(&str, (&str, &str)); 4] = [
    ("next_optimizer_state", OPTIMIZER_STATE),
    ("next_optimizer_state_tensorpack", TENSORPACK),
    ("next_parameters", TENSORPACK),
    ("next_neuron_reset_ledger", OPTIMIZER_STATE),
];

/// Admits the closed apply-optimizer shape or returns a static usage reason.
pub(super) fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = request_semantics::admit_optimizer_with_workload_configuration(
        request,
        "apply-optimizer requires a nonnull optimizer configuration",
        "apply-optimizer requires the nonnull originating workload",
    )?;
    for input in request.inputs() {
        let declared = INPUTS
            .iter()
            .chain([&OPTIONAL_INPUT])
            .find(|(role, _)| *role == input.name())
            .ok_or("apply-optimizer input role is not recognized")?;
        if (input.contract_id(), input.media_type()) != declared.1 {
            return Err("apply-optimizer input contract or media type differs");
        }
    }
    if INPUTS.iter().any(|(role, _)| {
        request
            .inputs()
            .iter()
            .filter(|input| input.name() == *role)
            .count()
            != 1
    }) {
        return Err("every apply-optimizer input role is required exactly once");
    }
    request_semantics::admit_exact_outputs(
        request,
        &OUTPUTS,
        "apply-optimizer publishes exactly the four next-state outputs",
    )?;
    Ok(configuration)
}
