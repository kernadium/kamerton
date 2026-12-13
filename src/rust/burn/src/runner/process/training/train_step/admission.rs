//! Engine-owned closed train-step role selection, before state or runtime admission.

use crate::process::admission::{OPTIMIZER_STATE, PROTOCOL, TENSORPACK, admit_exact_outputs};
use kamerton_contracts::v1::EngineRequest;

pub(super) fn roles(request: &EngineRequest) -> Result<(), &'static str> {
    let has = |role| request.inputs().iter().any(|input| input.name() == role);
    if ![
        "parameters",
        "input",
        "target",
        "initialization_record",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "freeze_selection",
    ]
    .into_iter()
    .all(has)
    {
        return Err("mandatory train-step input absent");
    }
    if has("last_reset_event") && !has("parameter_state_report") {
        return Err("last_reset_event requires parameter_state_report");
    }
    input_representations(request)?;
    outputs(request, has("diagnostic_capture_selection"))
}

fn input_representations(request: &EngineRequest) -> Result<(), &'static str> {
    for input in request.inputs() {
        let expected = match input.name() {
            "parameters" | "input" | "target" | "optimizer_state_tensorpack" => TENSORPACK,
            "optimizer_state" | "neuron_reset_ledger" => OPTIMIZER_STATE,
            "initialization_record" => (
                kamerton_configuration::INITIALIZATION_CONTRACT_ID,
                "application/json",
            ),
            "freeze_selection"
            | "parameter_state_report"
            | "last_reset_event"
            | "diagnostic_capture_selection" => PROTOCOL,
            _ => return Err("unknown train-step input"),
        };
        if (input.contract_id(), input.media_type()) != expected {
            return Err("train-step input contract or media type differs");
        }
    }
    Ok(())
}

fn outputs(request: &EngineRequest, diagnostic: bool) -> Result<(), &'static str> {
    let mut expected = vec![
        ("output", TENSORPACK),
        ("backward_output", TENSORPACK),
        ("gradient_snapshot", TENSORPACK),
        ("next_parameters", TENSORPACK),
        ("next_optimizer_state", OPTIMIZER_STATE),
        ("next_optimizer_state_tensorpack", TENSORPACK),
        ("next_neuron_reset_ledger", OPTIMIZER_STATE),
    ];
    if diagnostic {
        expected.push(("diagnostic_capture", TENSORPACK));
    }
    admit_exact_outputs(
        request,
        &expected,
        "train-step output inventory or representation differs",
    )
}
