//! Closed `reset-neurons` admission (PROTOCOL-001 `phase_payload_bindings.reset-neurons`) and
//! the request-local `reset_selection` leaf (`reset_selection_leaf`).
//!
//! The configuration is complete with a nonnull optimizer and, because a reset has no batch, a
//! null workload (NAMESPACE-001 `workload_configuration.null_rule`). The six state and
//! selection roles are required exactly once; `parameter_state_report` and `last_reset_event` are
//! optional; exactly the four next-state outputs and the produced `neuron_reset_event` publish.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue, canonicalize_protocol_json};

use crate::optimizer::OptimizerResetCoordinate;

use super::apply_inputs::is_canonical_decimal;
use super::apply_request::OUTPUTS as STATE_OUTPUTS;
use super::{
    json_parser,
    request_semantics::{self, INITIALIZATION, OPTIMIZER_STATE, PROTOCOL, TENSORPACK},
};

/// Required input roles with their exact contract and media type.
const INPUTS: [(&str, (&str, &str)); 6] = [
    ("initialization_record", INITIALIZATION),
    ("optimizer_state", OPTIMIZER_STATE),
    ("optimizer_state_tensorpack", TENSORPACK),
    ("parameters", TENSORPACK),
    ("neuron_reset_ledger", OPTIMIZER_STATE),
    ("reset_selection", PROTOCOL),
];
/// Optional input roles: the producer report of a later state and the last produced event.
const OPTIONAL_INPUTS: [(&str, (&str, &str)); 2] = [
    ("last_reset_event", PROTOCOL),
    ("parameter_state_report", PROTOCOL),
];
/// The produced event, published beside the four next-state outputs.
const EVENT_OUTPUT: (&str, (&str, &str)) = ("neuron_reset_event", PROTOCOL);

/// Admits the closed reset-neurons shape or returns a static usage reason.
pub(super) fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = request_semantics::admit_configuration(request)?;
    if configuration.optimizer_configuration().is_none() {
        return Err("reset-neurons requires a nonnull optimizer configuration");
    }
    if configuration.workload_configuration().is_some() {
        return Err("reset-neurons has no batch, so its workload configuration is null");
    }
    for input in request.inputs() {
        let declared = INPUTS
            .iter()
            .chain(&OPTIONAL_INPUTS)
            .find(|(role, _)| *role == input.name())
            .ok_or("reset-neurons input role is not recognized")?;
        if (input.contract_id(), input.media_type()) != declared.1 {
            return Err("reset-neurons input contract or media type differs");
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
        return Err("every reset-neurons input role is required exactly once");
    }
    let expected = [
        STATE_OUTPUTS[0],
        STATE_OUTPUTS[1],
        STATE_OUTPUTS[2],
        STATE_OUTPUTS[3],
        EVENT_OUTPUT,
    ];
    request_semantics::admit_exact_outputs(
        request,
        &expected,
        "reset-neurons publishes exactly the four next-state outputs and its event",
    )?;
    Ok(configuration)
}

/// Parses the canonical `{"selected_coordinates":[...]}` leaf: a nonempty, strictly ascending
/// list of closed `block_number`/`intermediate_index` pairs within the model's GRAPH-001 extents.
pub(super) fn selection(
    bytes: &[u8],
    configuration: &AdmittedConfiguration,
) -> Result<Vec<OptimizerResetCoordinate>, &'static str> {
    let value = json_parser::parse_json(bytes).map_err(|_| "reset selection is not JSON")?;
    if canonicalize_protocol_json(&value).ok().as_deref() != Some(bytes) {
        return Err("reset selection is not canonical protocol JSON");
    }
    let Some([(name, ProtocolJsonValue::Array(items))]) = value.object_members() else {
        return Err("reset selection must carry exactly selected_coordinates");
    };
    if name.as_ref() != "selected_coordinates" || items.is_empty() {
        return Err("reset selection must carry a nonempty selected_coordinates");
    }
    let model = configuration.model_configuration();
    let extent = |value: i32| u64::try_from(value).map_err(|_| "model extent is invalid");
    let bounds = (
        extent(model.block_count())?,
        extent(model.intermediate_width())?,
    );
    let coordinates = items
        .iter()
        .map(|item| coordinate(item, bounds))
        .collect::<Result<Vec<_>, _>>()?;
    if !coordinates.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err("selected coordinates must be strictly ascending");
    }
    Ok(coordinates)
}

fn coordinate(
    item: &ProtocolJsonValue,
    (block_count, intermediate_width): (u64, u64),
) -> Result<OptimizerResetCoordinate, &'static str> {
    let Some([(block_name, block), (index_name, index)]) = item.object_members() else {
        return Err("a selected coordinate must carry exactly block_number and intermediate_index");
    };
    if block_name.as_ref() != "block_number" || index_name.as_ref() != "intermediate_index" {
        return Err("a selected coordinate must carry exactly block_number and intermediate_index");
    }
    let (block, index) = (decimal(block)?, decimal(index)?);
    if block >= block_count || index >= intermediate_width {
        return Err("a selected coordinate is outside the model");
    }
    Ok(OptimizerResetCoordinate::new(block, index))
}

fn decimal(value: &ProtocolJsonValue) -> Result<u64, &'static str> {
    match value {
        ProtocolJsonValue::String(text) if is_canonical_decimal(text) => text
            .parse()
            .map_err(|_| "a selected coordinate is out of range"),
        _ => Err("a selected coordinate must be a canonical decimal string"),
    }
}
