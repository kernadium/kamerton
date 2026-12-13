//! No-batch reset envelope, saved-history pairing and complete five-member publication.

use super::super::admission::{OPTIMIZER_STATE, PROTOCOL, TENSORPACK, admit_exact_outputs};
use kamerton_contracts::v1::EngineRequest;

pub(super) fn roles(request: &EngineRequest) -> Result<(), &'static str> {
    let has = |role| request.inputs().iter().any(|input| input.name() == role);
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
        "reset_selection",
    ] {
        if !has(role) {
            return Err("mandatory reset input absent");
        }
    }
    if has("last_reset_event") && !has("parameter_state_report") {
        return Err("last_reset_event requires parameter_state_report");
    }
    inputs(request)?;
    outputs(request)
}

fn inputs(request: &EngineRequest) -> Result<(), &'static str> {
    for input in request.inputs() {
        let expected = match input.name() {
            "parameters" | "optimizer_state_tensorpack" => TENSORPACK,
            "optimizer_state" | "neuron_reset_ledger" => OPTIMIZER_STATE,
            "initialization_record" => (
                kamerton_configuration::INITIALIZATION_CONTRACT_ID,
                "application/json",
            ),
            "reset_selection" | "parameter_state_report" | "last_reset_event" => PROTOCOL,
            _ => return Err("unknown reset input"),
        };
        if (input.contract_id(), input.media_type()) != expected {
            return Err("reset input representation differs");
        }
    }
    Ok(())
}

fn outputs(request: &EngineRequest) -> Result<(), &'static str> {
    admit_exact_outputs(
        request,
        &[
            ("next_parameters", TENSORPACK),
            ("next_optimizer_state", OPTIMIZER_STATE),
            ("next_optimizer_state_tensorpack", TENSORPACK),
            ("next_neuron_reset_ledger", OPTIMIZER_STATE),
            ("neuron_reset_event", PROTOCOL),
        ],
        "reset must publish exactly four final-state members and its event",
    )
}
