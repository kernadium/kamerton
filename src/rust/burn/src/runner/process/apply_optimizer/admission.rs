//! Closed ordinary snapshot consumer roles; no input/target batch is accepted or executed.

use super::super::admission::{OPTIMIZER_STATE, PROTOCOL, TENSORPACK, admit_exact_outputs};
use kamerton_contracts::v1::EngineRequest;

pub(super) fn roles(request: &EngineRequest) -> Result<(), &'static str> {
    let required = [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
        "freeze_selection",
        "gradient_snapshot",
        "gradient_snapshot_report",
    ];
    if !required
        .iter()
        .all(|role| request.inputs().iter().any(|input| input.name() == *role))
    {
        return Err("mandatory apply-optimizer input absent");
    }
    inputs(request)?;
    outputs(request)
}

fn inputs(request: &EngineRequest) -> Result<(), &'static str> {
    for input in request.inputs() {
        let expected = match input.name() {
            "parameters" | "optimizer_state_tensorpack" | "gradient_snapshot" => TENSORPACK,
            "optimizer_state" | "neuron_reset_ledger" => OPTIMIZER_STATE,
            "initialization_record" => (
                kamerton_configuration::INITIALIZATION_CONTRACT_ID,
                "application/json",
            ),
            "freeze_selection" | "gradient_snapshot_report" | "last_reset_event" => PROTOCOL,
            _ => return Err("unknown apply-optimizer input"),
        };
        if (input.contract_id(), input.media_type()) != expected {
            return Err("apply-optimizer input representation differs");
        }
    }
    Ok(())
}

pub(in crate::process) fn outputs(request: &EngineRequest) -> Result<(), &'static str> {
    admit_exact_outputs(
        request,
        &[
            ("next_parameters", TENSORPACK),
            ("next_optimizer_state", OPTIMIZER_STATE),
            ("next_optimizer_state_tensorpack", TENSORPACK),
            ("next_neuron_reset_ledger", OPTIMIZER_STATE),
        ],
        "apply-optimizer output inventory or representation differs",
    )
}
