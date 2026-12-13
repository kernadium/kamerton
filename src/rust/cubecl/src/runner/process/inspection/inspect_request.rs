//! PROTOCOL-001 inspect's exact parameter role, optional evidence pairs and diagnostic output.
use super::request_semantics;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};

const TENSORPACK: (&str, &str) = (
    kamerton_tensorpack::CONTRACT_ID,
    kamerton_tensorpack::MEDIA_TYPE,
);
const PROTOCOL: (&str, &str) = (ENGINE_PROTOCOL_CONTRACT_ID, "application/json");
const INPUTS: [(&str, (&str, &str)); 9] = [
    ("parameters", TENSORPACK),
    ("activation_cache", TENSORPACK),
    ("activation_cache_report", PROTOCOL),
    ("gradient_snapshot", TENSORPACK),
    ("gradient_snapshot_report", PROTOCOL),
    ("diagnostic_capture", TENSORPACK),
    ("diagnostic_capture_report", PROTOCOL),
    (
        "optimizer_state",
        ("kamerton:optimizer_state:1.0", "application/json"),
    ),
    ("optimizer_state_tensorpack", TENSORPACK),
];

pub(super) struct InspectAdmission {
    pub(super) configuration: AdmittedConfiguration,
    pub(super) unserved_group: Option<&'static str>,
}

pub(super) fn admit(request: &EngineRequest) -> Result<InspectAdmission, &'static str> {
    let configuration = request_semantics::admit_configuration(request)?;
    let unserved_group = admit_inputs(request)?;
    if !matches!(request.expected_outputs(), [output] if output.name() == "diagnostic_snapshot"
        && (output.contract_id(), output.media_type()) == PROTOCOL)
    {
        return Err("inspect publishes exactly diagnostic_snapshot protocol JSON");
    }
    Ok(InspectAdmission {
        configuration,
        unserved_group,
    })
}

fn admit_inputs(request: &EngineRequest) -> Result<Option<&'static str>, &'static str> {
    for input in request.inputs() {
        let (_, expected) = INPUTS
            .iter()
            .find(|(name, _)| *name == input.name())
            .ok_or("inspect input role is not recognized")?;
        if (input.contract_id(), input.media_type()) != *expected {
            return Err("inspect input contract or media type differs");
        }
    }
    let count = |role| {
        request
            .inputs()
            .iter()
            .filter(|input| input.name() == role)
            .count()
    };
    if count("parameters") != 1 {
        return Err("inspect requires exactly one parameters artifact");
    }
    let mut unserved_group = None;
    for pair in INPUTS[1..].as_chunks::<2>().0 {
        let counts = (count(pair[0].0), count(pair[1].0));
        match counts {
            (0, 0) => {}
            (1, 1) => {
                if !matches!(
                    pair[0].0,
                    "gradient_snapshot"
                        | "activation_cache"
                        | "optimizer_state"
                        | "diagnostic_capture"
                ) {
                    unserved_group.get_or_insert(pair[0].0);
                }
            }
            _ => return Err("inspect optional evidence groups must be complete unique pairs"),
        }
    }
    Ok(unserved_group)
}
