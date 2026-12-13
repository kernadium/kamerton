//! Actual authenticated step TensorPacks retain canonical tensor names under step artifact roles.

use super::{reference, request};
use crate::process::{
    graph,
    when_ordinary_boundary_is_admitted_tests::{Fixture, with_inputs},
};
use kamerton_contracts::v1::ElementDataType;
use kamerton_runner_support::authenticate_inputs;
use std::error::Error;

fn read(input_name: &str) -> Result<Result<graph::GraphSources, (u8, String)>, Box<dyn Error>> {
    let base = request(&["step_00000000_input", "step_00000000_target"], "", None)?;
    let input = graph::encode(
        input_name,
        ElementDataType::Binary32,
        &[1, 2],
        [3.0_f32, 4.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
    .map_err(|(_, reason)| reason)?;
    let target = graph::encode(
        "target",
        ElementDataType::Binary32,
        &[1, 2],
        [0.1_f32, 0.2]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
    .map_err(|(_, reason)| reason)?;
    let fixture = Fixture::new()?;
    let inputs = base
        .inputs()
        .iter()
        .map(|artifact| {
            let bytes = match artifact.name() {
                "step_00000000_input" => input.as_slice(),
                "step_00000000_target" => target.as_slice(),
                _ => b"{}",
            };
            std::fs::write(fixture.0.join(artifact.path()), bytes)?;
            Ok(reference(artifact.name(), bytes))
        })
        .collect::<Result<Vec<_>, std::io::Error>>()?;
    let request = with_inputs(&base, inputs);
    let admission = super::super::admit(&request)?;
    let names = request
        .inputs()
        .iter()
        .map(|input| input.name())
        .collect::<Vec<_>>();
    let authenticated = authenticate_inputs(&fixture.0.join("request.json"), &request, &names)
        .map_err(|error| format!("{error:?}"))?;
    Ok(graph::sources_named(
        &request,
        &authenticated,
        &admission.configuration,
        ("step_00000000_input", "step_00000000_target"),
    ))
}

#[test]
fn should_decode_canonical_input_and_target_tensors_without_relabeling_payload_records()
-> Result<(), Box<dyn Error>> {
    // Given: a step-prefixed input artifact containing an unprefixed tensor record.
    let role = "input";
    // When: decode its authenticated input/target batch.
    let batch = read(role)?.map_err(|(_, reason)| reason)?;
    // Then: the canonical input shape and values survive unchanged.
    assert_eq!(batch.shape.dimensions(), [1, 2]);
    assert_eq!(batch.values, [3.0, 4.0]);
    let Some(graph::Target::MeanSquaredError(shape, values)) = batch.target else {
        return Err("target absent".into());
    };
    // And: unrounded original FP32 target values survive; role-prefixed tensor names refuse.
    assert_eq!(shape.dimensions(), [1, 2]);
    assert_eq!(values, [0.1_f32, 0.2]);
    assert_eq!(
        read("step_00000000_input")?.err().map(|error| error.0),
        Some(2)
    );
    Ok(())
}
