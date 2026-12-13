//! Exact train pairing and order are admitted before any artifact I/O or execution.

use super::super::protocol::dispatch_test_support::valid_request_values;
use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest};
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::forward(false)]
#[case::reversed(true)]
fn should_admit_numeric_order_when_train_pairs_are_complete_in_any_transport_order(
    #[case] reversed: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: two complete pairs whose role order is not an execution instruction.
    let mut values = valid_request_values("train", EducationalExecutionProfile::Binary32Diagnostic);
    let mut inputs = values.inputs.to_vec();
    let first = inputs
        .iter()
        .find(|input| input.name() == "step_00000000_input")
        .ok_or("input")?
        .clone();
    inputs.extend([
        rename(&first, "step_00000001_target"),
        rename(&first, "step_00000001_input"),
    ]);
    if reversed {
        inputs.reverse();
    }
    values.inputs = inputs.into();
    let request = EngineRequest::new(values);
    // When: the train-specific closed role admission constructs the ordered sequence.
    let admitted = super::train_request::admit(&request)?;
    // Then: execution order is ordinal then input/target, with no artifact-content substitution.
    assert_eq!(
        admitted
            .steps
            .iter()
            .map(|pair| pair.ordinal.as_str())
            .collect::<Vec<_>>(),
        ["00000000", "00000001"]
    );
    assert_eq!(admitted.steps[1].input.name(), "step_00000001_input");
    assert_eq!(admitted.steps[1].target.name(), "step_00000001_target");
    Ok(())
}

#[rstest]
#[case::empty("empty")]
#[case::missing_pair_member("missing")]
#[case::duplicate("duplicate")]
#[case::gap("step_00000001_input")]
#[case::short("step_0000000_input")]
#[case::long("step_000000000_input")]
#[case::nondecimal("step_0000000a_input")]
#[case::sign("step_+0000000_input")]
#[case::suffix("step_00000000_output")]
#[case::trailing("step_00000000_input_extra")]
#[case::unicode("step_0000000١_input")]
#[case::ordinary_input("input")]
#[case::missing_output("output")]
#[case::wrong_media("media")]
fn should_refuse_sequence_when_train_roles_are_not_the_closed_contiguous_inventory(
    #[case] mutation: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one valid train envelope with one adjacent role, pairing or typed-output defect.
    let mut values = valid_request_values("train", EducationalExecutionProfile::Binary32Diagnostic);
    let mut inputs = values.inputs.to_vec();
    let index = inputs
        .iter()
        .position(|input| input.name() == "step_00000000_input")
        .ok_or("input")?;
    match mutation {
        "empty" => inputs.retain(|input| !input.name().starts_with("step_")),
        "missing" => {
            inputs.remove(index);
        }
        "duplicate" => inputs.push(inputs[index].clone()),
        "output" => values.expected_outputs = Box::new([]),
        "media" => {
            let original = &inputs[index];
            inputs[index] = ArtifactReference::new(
                original.name().into(),
                original.contract_id().into(),
                "application/json".into(),
                original.path().into(),
                original.byte_count().into(),
                original.sha256().into(),
            );
        }
        role => inputs[index] = rename(&inputs[index], role),
    }
    values.inputs = inputs.into();
    // When: semantic admission runs without opening the declared files.
    let request = EngineRequest::new(values);
    let result = super::train_request::admit(&request);
    // Then: the invalid request cannot reach a native step or manufacture an ordered sequence.
    assert!(result.is_err());
    Ok(())
}

fn rename(reference: &ArtifactReference, name: &str) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        reference.contract_id().into(),
        reference.media_type().into(),
        reference.path().into(),
        reference.byte_count().into(),
        reference.sha256().into(),
    )
}
