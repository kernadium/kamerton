//! Closed backward-from-cache admission and its build-owned HIP route.

use std::error::Error;

use crate::engine::CubeClRuntimeRoute;

use super::backward_from_cache_request;
use super::parse_request;
use super::request_test_support::{
    PROTOCOL, RequestFixture, SINGLE_BLOCK_MODEL, TENSORPACK, WORKLOAD, build_request,
};
use super::runtime_adapter::require_compiled_route;

const INPUTS: [(&str, (&str, &str)); 4] = [
    ("activation_cache", TENSORPACK),
    ("activation_cache_report", PROTOCOL),
    ("parameters", TENSORPACK),
    ("target", TENSORPACK),
];
const OUTPUTS: [(&str, (&str, &str)); 2] = [
    ("backward_output", TENSORPACK),
    ("gradient_snapshot", TENSORPACK),
];

/// Declared roles, each with its exact contract and media type.
type Roles = Vec<(&'static str, (&'static str, &'static str))>;

/// One backward-from-cache request with `inputs`, `outputs` and the workload section.
fn request(inputs: &Roles, outputs: &Roles, workload: &str) -> String {
    build_request(
        RequestFixture {
            verb: "backward-from-cache",
            request_id: "cached-1",
            model: SINGLE_BLOCK_MODEL,
            optimizer: "null",
            workload,
        },
        inputs,
        outputs,
    )
}

/// Admits one shape and names the outcome: "served", the unserved role, or "refused".
fn admit(inputs: &Roles, outputs: &Roles, workload: &str) -> Result<&'static str, Box<dyn Error>> {
    let request = parse_request(request(inputs, outputs, workload).as_bytes())?;
    Ok(match backward_from_cache_request::admit(&request) {
        Ok(admission) => admission.unserved_role.unwrap_or("served"),
        Err(_) => "refused",
    })
}

#[test]
fn should_admit_only_the_closed_cached_backward_shape() -> Result<(), Box<dyn Error>> {
    // Given: the closed shape, the capture variant, and shapes that each break one rule.
    let with = |extra: &[(&'static str, (&'static str, &'static str))]| {
        let mut inputs = INPUTS.to_vec();
        inputs.extend_from_slice(extra);
        inputs
    };
    let outputs = OUTPUTS.to_vec();
    let mut captured = outputs.clone();
    captured.push(("diagnostic_capture", TENSORPACK));
    let mut mistyped = INPUTS.to_vec();
    mistyped[1] = ("activation_cache_report", TENSORPACK);
    let shapes: Vec<(Roles, Roles, &str)> = vec![
        (with(&[]), outputs.clone(), WORKLOAD),
        (
            with(&[("diagnostic_capture_selection", PROTOCOL)]),
            captured.clone(),
            WORKLOAD,
        ),
        (
            with(&[("diagnostic_capture_selection", PROTOCOL)]),
            outputs.clone(),
            WORKLOAD,
        ),
        (with(&[]), captured, WORKLOAD),
        (INPUTS[1..].to_vec(), outputs.clone(), WORKLOAD),
        (with(&[("input", TENSORPACK)]), outputs.clone(), WORKLOAD),
        (mistyped, outputs.clone(), WORKLOAD),
        (with(&[]), outputs[..1].to_vec(), WORKLOAD),
        (
            with(&[]),
            outputs.clone(),
            r#"{"batch_size":1,"loss_identity":null}"#,
        ),
        (with(&[]), outputs, "null"),
    ];

    // When: each shape is admitted.
    let outcomes = shapes
        .iter()
        .map(|(inputs, outputs, workload)| admit(inputs, outputs, workload))
        .collect::<Result<Vec<_>, _>>()?;

    // Then: the closed shape is served, the paired capture is reported, the rest are refused.
    let mut expected = vec!["served", "diagnostic_capture_selection"];
    expected.extend(["refused"; 8]);
    assert_eq!(outcomes, expected);
    Ok(())
}

#[test]
fn should_admit_only_runtime_routes_compiled_into_this_executable() {
    // Given: the sole shipped runtime route, HIP.
    let route = CubeClRuntimeRoute::HipAccelerator;

    // When: backward-from-cache checks that route before any device work.
    let served = require_compiled_route(route).is_ok();

    // Then: the compiled routes are admitted; this is not a physical-device claim.
    assert_eq!(served, cfg!(feature = "hip"));
}
