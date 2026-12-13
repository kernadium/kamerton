//! Closed cyclic and non-cyclic train producer report lineage validation tests.

use super::validate;
use crate::operation_error::OperationFailureClass;

const PROTOCOL_CONTROL_ROLE: &str = "train_sequence_control";
const PROTOCOL_MAXIMUM_STEPS: u64 = 2_147_483_647;
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, ProtocolJsonValue,
    snapshot_json::{object, string},
};
use rstest::rstest;
use std::error::Error;

fn artifact(name: &str, contract: &str, media: &str, fill: &str) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        contract.into(),
        media.into(),
        format!("{name}.bin").into(),
        "64".into(),
        fill.repeat(64).into(),
    )
}

fn content(reference: &ArtifactReference) -> ProtocolJsonValue {
    object(vec![
        ("name", string(reference.name())),
        ("contract_id", string(reference.contract_id())),
        ("media_type", string(reference.media_type())),
        ("byte_count", string(reference.byte_count())),
        ("sha256", string(reference.sha256())),
    ])
}

fn cyclic_inputs(pairs: &[(&str, &str)]) -> Vec<ArtifactReference> {
    let mut inputs = vec![artifact(
        PROTOCOL_CONTROL_ROLE,
        ENGINE_PROTOCOL_CONTRACT_ID,
        "application/json",
        "b",
    )];
    for (ordinal, (in_fill, tgt_fill)) in pairs.iter().enumerate() {
        inputs.push(artifact(
            &format!("step_{ordinal:08}_input"),
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
            in_fill,
        ));
        inputs.push(artifact(
            &format!("step_{ordinal:08}_target"),
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
            tgt_fill,
        ));
    }
    inputs
}

fn update_json(
    before_count: &str,
    after_count: &str,
    before_gen: &str,
    after_gen: &str,
) -> ProtocolJsonValue {
    object(vec![
        (
            "before",
            object(vec![
                ("parameter_generation_id", string(before_gen.repeat(64))),
                ("update_count", string(before_count)),
            ]),
        ),
        (
            "after",
            object(vec![
                ("parameter_generation_id", string(after_gen.repeat(64))),
                ("update_count", string(after_count)),
            ]),
        ),
    ])
}

fn step_json(
    ordinal: &str,
    input: &ArtifactReference,
    target: &ArtifactReference,
    loss: ProtocolJsonValue,
    incoming: &str,
    outgoing: &str,
) -> ProtocolJsonValue {
    object(vec![
        ("step_ordinal", string(ordinal)),
        ("input_artifact_identity", content(input)),
        ("target_artifact_identity", content(target)),
        ("loss", loss),
        (
            "incoming_parameter_generation_id",
            string(incoming.repeat(64)),
        ),
        (
            "outgoing_parameter_generation_id",
            string(outgoing.repeat(64)),
        ),
    ])
}

struct CyclicValidCase {
    before_count: &'static str,
    after_count: &'static str,
    before_gen: &'static str,
    after_gen: &'static str,
    ordinal: &'static str,
    pair_index: usize,
    incoming: &'static str,
    outgoing: &'static str,
    expected: u64,
}

#[rstest]
#[case::single_step(CyclicValidCase {
    before_count: "0", after_count: "1", before_gen: "a", after_gen: "b",
    ordinal: "00000000", pair_index: 0, incoming: "a", outgoing: "b", expected: 1,
})]
#[case::wrapped_multi_step(CyclicValidCase {
    before_count: "10", after_count: "17", before_gen: "a", after_gen: "c",
    ordinal: "00000000", pair_index: 0, incoming: "b", outgoing: "c", expected: 7,
})]
#[case::wrapped_ordinal_two(CyclicValidCase {
    before_count: "0", after_count: "6", before_gen: "a", after_gen: "f",
    ordinal: "00000002", pair_index: 2, incoming: "e", outgoing: "f", expected: 6,
})]
fn should_validate_cyclic_final_step_provenance_and_return_completed_updates(
    #[case] case: CyclicValidCase,
) -> Result<(), Box<dyn Error>> {
    // Given: K=3 distinct cyclic pairs and a valid single final-step provenance record.
    let inputs = cyclic_inputs(&[("1", "2"), ("3", "4"), ("5", "6")]);
    let input = &inputs[1 + 2 * case.pair_index];
    let target = &inputs[2 + 2 * case.pair_index];
    let update = update_json(
        case.before_count,
        case.after_count,
        case.before_gen,
        case.after_gen,
    );
    let steps = vec![step_json(
        case.ordinal,
        input,
        target,
        ProtocolJsonValue::Number("0.5".into()),
        case.incoming,
        case.outgoing,
    )];
    // When: producer_train validates the cyclic report joins.
    let observed = validate(&steps, &update, &inputs).map_err(|e| format!("{e:?}"))?;
    // Then: the completed update count matches after - before.
    assert_eq!(observed, case.expected);
    Ok(())
}

#[rstest]
#[case::bad_control_media(
    "bad_control_media",
    OperationFailureClass::Usage,
    "train sequence control contract/media differs"
)]
#[case::repeated_pair(
    "repeated_pair",
    OperationFailureClass::Usage,
    "cyclic train request repeats an (input, target) pair identity"
)]
#[case::bad_step_role(
    "bad_step_role",
    OperationFailureClass::Usage,
    "invalid train step role"
)]
#[case::bad_step_format(
    "bad_step_format",
    OperationFailureClass::Usage,
    "train step input must be TensorPack"
)]
#[case::gap_ordinal(
    "gap_ordinal",
    OperationFailureClass::Usage,
    "train steps require one input and target per contiguous ordinal"
)]
#[case::incomplete_pair(
    "incomplete_pair",
    OperationFailureClass::Usage,
    "train steps require one input and target per contiguous ordinal"
)]
#[case::zero_completed(
    "zero_completed",
    OperationFailureClass::Usage,
    "cyclic train producer update count is outside session bounds"
)]
#[case::excess_completed(
    "excess_completed",
    OperationFailureClass::Usage,
    "cyclic train producer update count is outside session bounds"
)]
#[case::empty_steps(
    "empty_steps",
    OperationFailureClass::Usage,
    "cyclic train producer must carry exactly one final inline transition"
)]
#[case::two_steps(
    "two_steps",
    OperationFailureClass::Usage,
    "cyclic train producer must carry exactly one final inline transition"
)]
#[case::wrong_ordinal(
    "wrong_ordinal",
    OperationFailureClass::Usage,
    "train step evidence is not a contiguous advancing generation chain"
)]
#[case::outgoing_mismatch(
    "outgoing_mismatch",
    OperationFailureClass::Usage,
    "train step evidence does not end at the published generation"
)]
#[case::same_generation(
    "same_generation",
    OperationFailureClass::Usage,
    "cyclic train producer inline transition is not contiguous or source-bound"
)]
#[case::single_incoming_mismatch(
    "single_incoming_mismatch",
    OperationFailureClass::Usage,
    "cyclic train producer inline transition is not contiguous or source-bound"
)]
#[case::multi_incoming_stalled(
    "multi_incoming_stalled",
    OperationFailureClass::Usage,
    "cyclic train producer inline transition is not contiguous or source-bound"
)]
#[case::non_binary32_loss(
    "non_binary32_loss",
    OperationFailureClass::Usage,
    "train step loss is not exact binary32"
)]
#[case::non_numeric_loss(
    "non_numeric_loss",
    OperationFailureClass::Io,
    "train step loss is not numeric"
)]
#[case::non_canonical_count(
    "non_canonical_count",
    OperationFailureClass::Io,
    "update count is not a canonical decimal string"
)]
fn should_refuse_planted_defect_in_cyclic_producer_train_lineage(
    #[case] defect: &str,
    #[case] expected_class: OperationFailureClass,
    #[case] expected_message: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a valid K=3 cyclic train report with one planted defect.
    let mut inputs = cyclic_inputs(&[("1", "2"), ("3", "4"), ("5", "6")]);
    let mut update = update_json("0", "7", "a", "c");
    let mut steps = vec![step_json(
        "00000000",
        &inputs[1],
        &inputs[2],
        ProtocolJsonValue::Number("0.5".into()),
        "b",
        "c",
    )];
    apply_cyclic_defect(&mut inputs, &mut update, &mut steps, defect)?;
    // When: cyclic producer validation checks the tampered lineage.
    let failure = validate(&steps, &update, &inputs)
        .err()
        .ok_or("defective cyclic lineage must refuse")?;
    // Then: exact expected failure class and message are preserved.
    assert_eq!(
        std::mem::discriminant(&failure.class),
        std::mem::discriminant(&expected_class),
        "{failure:?}"
    );
    assert_eq!(failure.message, expected_message);
    Ok(())
}

fn apply_cyclic_defect(
    inputs: &mut Vec<ArtifactReference>,
    update: &mut ProtocolJsonValue,
    steps: &mut Vec<ProtocolJsonValue>,
    defect: &str,
) -> Result<(), Box<dyn Error>> {
    if apply_input_defect(inputs, defect) || apply_count_defect(update, defect) {
        return Ok(());
    }
    apply_step_defect(inputs, steps, defect)
}

fn apply_input_defect(inputs: &mut Vec<ArtifactReference>, defect: &str) -> bool {
    match defect {
        "bad_control_media" => {
            inputs[0] = artifact(
                PROTOCOL_CONTROL_ROLE,
                kamerton_tensorpack::CONTRACT_ID,
                kamerton_tensorpack::MEDIA_TYPE,
                "b",
            );
        }
        "repeated_pair" => *inputs = cyclic_inputs(&[("1", "2"), ("1", "2")]),
        "bad_step_role" => inputs.push(artifact(
            "step_0_input",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
            "9",
        )),
        "bad_step_format" => {
            inputs[1] = artifact(
                "step_00000000_input",
                ENGINE_PROTOCOL_CONTRACT_ID,
                "application/json",
                "1",
            );
        }
        "gap_ordinal" => inputs.retain(|a| !a.name().starts_with("step_00000001_")),
        "incomplete_pair" => inputs.retain(|a| a.name() != "step_00000002_target"),
        _ => return false,
    }
    true
}

fn apply_count_defect(update: &mut ProtocolJsonValue, defect: &str) -> bool {
    match defect {
        "zero_completed" => *update = update_json("5", "5", "a", "c"),
        "excess_completed" => {
            let too_big = (PROTOCOL_MAXIMUM_STEPS + 1).to_string();
            *update = update_json("0", &too_big, "a", "c");
        }
        "single_incoming_mismatch" => *update = update_json("0", "1", "a", "c"),
        "non_canonical_count" => *update = update_json("00", "7", "a", "c"),
        _ => return false,
    }
    true
}

fn apply_step_defect(
    inputs: &[ArtifactReference],
    steps: &mut Vec<ProtocolJsonValue>,
    defect: &str,
) -> Result<(), Box<dyn Error>> {
    let half = ProtocolJsonValue::Number("0.5".into());
    match defect {
        "empty_steps" => steps.clear(),
        "two_steps" => steps.push(steps[0].clone()),
        "wrong_ordinal" => steps[0] = step_json("00000001", &inputs[3], &inputs[4], half, "b", "c"),
        "outgoing_mismatch" => {
            steps[0] = step_json("00000000", &inputs[1], &inputs[2], half, "b", "d");
        }
        "same_generation" => {
            steps[0] = step_json("00000000", &inputs[1], &inputs[2], half, "c", "c");
        }
        "multi_incoming_stalled" => {
            steps[0] = step_json("00000000", &inputs[1], &inputs[2], half, "a", "c");
        }
        "non_binary32_loss" => {
            let loss = ProtocolJsonValue::Number("0.10000000000000001".into());
            steps[0] = step_json("00000000", &inputs[1], &inputs[2], loss, "b", "c");
        }
        "non_numeric_loss" => {
            steps[0] = step_json("00000000", &inputs[1], &inputs[2], string("0.5"), "b", "c");
        }
        _ => return Err("unknown defect".into()),
    }
    Ok(())
}

#[test]
fn should_preserve_non_cyclic_contiguous_train_chain_validation() -> Result<(), Box<dyn Error>> {
    // Given: two contiguous non-cyclic train steps without train_sequence_control.
    let inputs = vec![
        artifact(
            "step_00000000_input",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
            "1",
        ),
        artifact(
            "step_00000000_target",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
            "2",
        ),
        artifact(
            "step_00000001_input",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
            "3",
        ),
        artifact(
            "step_00000001_target",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
            "4",
        ),
    ];
    let update = update_json("0", "2", "a", "c");
    let steps = vec![
        step_json(
            "00000000",
            &inputs[0],
            &inputs[1],
            ProtocolJsonValue::Number("0.5".into()),
            "a",
            "b",
        ),
        step_json(
            "00000001",
            &inputs[2],
            &inputs[3],
            ProtocolJsonValue::Number("0.25".into()),
            "b",
            "c",
        ),
    ];
    // When: non-cyclic producer validation checks the complete chain.
    let observed = validate(&steps, &update, &inputs).map_err(|e| format!("{e:?}"))?;
    // Then: step count equals steps.len(), and a broken chain precedes non-numeric loss as Usage.
    assert_eq!(observed, 2);
    let broken_and_non_numeric = vec![step_json(
        "00000000",
        &inputs[0],
        &inputs[1],
        string("not-a-number"),
        "d",
        "b",
    )];
    let precedence = validate(&broken_and_non_numeric, &update, &inputs)
        .err()
        .ok_or("broken chain with non-numeric loss must refuse")?;
    assert!(matches!(precedence.class, OperationFailureClass::Usage));
    assert_eq!(precedence.message, "train producer step chain differs");
    Ok(())
}
