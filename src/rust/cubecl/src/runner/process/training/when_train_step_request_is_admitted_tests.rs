//! Closed train-step admission and its build-owned HIP route.

use std::error::Error;

use crate::engine::CubeClRuntimeRoute;

use super::parse_request;
use super::request_test_support::{
    OPTIMIZER, PROTOCOL, RequestFixture, SINGLE_BLOCK_MODEL, STATE, TENSORPACK, WORKLOAD,
    build_request,
};
use super::runtime_adapter::require_compiled_route;
use super::train_step_request;

const MANDATORY_INPUTS: [(&str, (&str, &str)); 8] = [
    ("freeze_selection", PROTOCOL),
    (
        "initialization_record",
        ("kamerton:initialization:1.0", "application/json"),
    ),
    ("input", TENSORPACK),
    ("optimizer_state", STATE),
    ("optimizer_state_tensorpack", TENSORPACK),
    ("parameters", TENSORPACK),
    ("neuron_reset_ledger", STATE),
    ("target", TENSORPACK),
];
const MANDATORY_OUTPUTS: [(&str, (&str, &str)); 7] = [
    ("backward_output", TENSORPACK),
    ("gradient_snapshot", TENSORPACK),
    ("next_optimizer_state", STATE),
    ("next_optimizer_state_tensorpack", TENSORPACK),
    ("next_parameters", TENSORPACK),
    ("next_neuron_reset_ledger", STATE),
    ("output", TENSORPACK),
];

/// One train-step request with `inputs`, `outputs` and the optimizer and workload sections.
fn request(
    inputs: &[(&str, (&str, &str))],
    outputs: &[(&str, (&str, &str))],
    (optimizer, workload): (&str, &str),
) -> String {
    build_request(
        RequestFixture {
            verb: "train-step",
            request_id: "train-1",
            model: SINGLE_BLOCK_MODEL,
            optimizer,
            workload,
        },
        inputs,
        outputs,
    )
}

/// Admits one shape and names the outcome: the unserved role, "served" or "refused".
fn admit(
    inputs: &[(&str, (&str, &str))],
    outputs: &[(&str, (&str, &str))],
    sections: (&str, &str),
) -> Result<&'static str, Box<dyn Error>> {
    let request = parse_request(request(inputs, outputs, sections).as_bytes())?;
    Ok(match train_step_request::admit(&request) {
        Ok(admission) => admission.unserved_role.unwrap_or("served"),
        Err(_) => "refused",
    })
}

/// Declared roles, each with its exact contract and media type.
type Roles = Vec<(&'static str, (&'static str, &'static str))>;

/// Shapes that each change one admission rule, with the outcome each must have.
fn shapes() -> Vec<(Roles, Roles, &'static str)> {
    let with = |extra: &[(&'static str, (&'static str, &'static str))]| {
        let mut inputs = MANDATORY_INPUTS.to_vec();
        inputs.extend_from_slice(extra);
        inputs
    };
    let capture = ("diagnostic_capture", TENSORPACK);
    let mut outputs_with_capture = MANDATORY_OUTPUTS.to_vec();
    outputs_with_capture.push(capture);
    vec![
        (with(&[]), MANDATORY_OUTPUTS.to_vec(), "served"),
        (
            with(&[("parameter_state_report", PROTOCOL)]),
            MANDATORY_OUTPUTS.to_vec(),
            "served",
        ),
        (
            with(&[("last_reset_event", PROTOCOL)]),
            MANDATORY_OUTPUTS.to_vec(),
            "refused",
        ),
        (
            with(&[("diagnostic_capture_selection", PROTOCOL)]),
            outputs_with_capture.clone(),
            "diagnostic_capture_selection",
        ),
        (
            MANDATORY_INPUTS[1..].to_vec(),
            MANDATORY_OUTPUTS.to_vec(),
            "refused",
        ),
        (
            with(&[("input", TENSORPACK)]),
            MANDATORY_OUTPUTS.to_vec(),
            "refused",
        ),
        (
            with(&[
                ("last_reset_event", PROTOCOL),
                ("last_reset_event", PROTOCOL),
            ]),
            MANDATORY_OUTPUTS.to_vec(),
            "refused",
        ),
        (
            with(&[("gradient_snapshot", TENSORPACK)]),
            MANDATORY_OUTPUTS.to_vec(),
            "refused",
        ),
        (
            with(&[("last_reset_event", TENSORPACK)]),
            MANDATORY_OUTPUTS.to_vec(),
            "refused",
        ),
        (with(&[]), MANDATORY_OUTPUTS[1..].to_vec(), "refused"),
        (with(&[]), outputs_with_capture, "refused"),
        (
            with(&[("diagnostic_capture_selection", PROTOCOL)]),
            MANDATORY_OUTPUTS.to_vec(),
            "refused",
        ),
        (
            with(&[]),
            [MANDATORY_OUTPUTS.as_slice(), &[("loss", TENSORPACK)]].concat(),
            "refused",
        ),
    ]
}

#[test]
fn should_admit_only_the_closed_shape_when_a_train_step_request_is_parsed()
-> Result<(), Box<dyn Error>> {
    // Given: the closed shape, each optional role, and shapes that each break one rule: a
    // missing or duplicated role, an unknown role, a wrong contract, a missing, conditional or
    // extra output, and configurations without an optimizer or without a loss.
    let shapes = shapes();
    let sections = (OPTIMIZER, WORKLOAD);

    // When: each shape is admitted.
    let mut outcomes = Vec::new();
    for (inputs, outputs, _) in &shapes {
        outcomes.push(admit(inputs, outputs, sections)?);
    }
    let without_optimizer = admit(&MANDATORY_INPUTS, &MANDATORY_OUTPUTS, ("null", WORKLOAD))?;
    let without_loss = admit(
        &MANDATORY_INPUTS,
        &MANDATORY_OUTPUTS,
        (OPTIMIZER, r#"{"batch_size":1,"loss_identity":null}"#),
    )?;

    // Then: only the closed shape is served, each optional role is reported unserved, and
    // every broken rule is refused.
    let expected = shapes
        .iter()
        .map(|(_, _, outcome)| *outcome)
        .collect::<Vec<_>>();
    assert_eq!(outcomes, expected);
    assert_eq!([without_optimizer, without_loss], ["refused", "refused"]);
    Ok(())
}

#[test]
fn should_admit_only_runtime_routes_compiled_into_this_executable() {
    // Given: the sole shipped runtime route, HIP.
    let route = CubeClRuntimeRoute::HipAccelerator;

    // When: train-step checks that route before any device work.
    let served = require_compiled_route(route).is_ok();

    // Then: the compiled routes are admitted; this is not a physical-device claim.
    assert_eq!(served, cfg!(feature = "hip"));
}
