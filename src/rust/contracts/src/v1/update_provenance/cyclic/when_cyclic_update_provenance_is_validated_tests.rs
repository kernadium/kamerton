//! Cyclic `train_sequence_control` producer-report provenance validation tests.

use std::error::Error;

use rstest::rstest;

use super::super::super::producer_report::when_producer_report_is_validated_tests::{
    base_report, hex_digest, train_step_json,
};
use super::super::super::{
    ArtifactReference, EngineReport, SuccessfulProducerReport, SuccessfulProducerReportDecodeError,
    serialize_report,
};
use super::super::validate_update_provenance;

enum PairSetShape {
    Distinct,
    DuplicateIdentity,
}

enum InlineRecordShape {
    SingleFinal,
    MultipleRecords,
}

struct CyclicReportSpec<'spec> {
    completed: &'spec str,
    step_ordinal: &'spec str,
    incoming_digit: char,
    outgoing_digit: char,
    pairs: PairSetShape,
    records: InlineRecordShape,
}

fn cyclic_step_artifact(name: &str, digit: char) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        "kamerton:tensorpack:1.0".into(),
        "application/vnd.kamerton.tensorpack.v1".into(),
        format!("{name}.bin").into(),
        "16".into(),
        hex_digest(digit),
    )
}

fn cyclic_train_report(
    spec: CyclicReportSpec<'_>,
) -> Result<SuccessfulProducerReport, Box<dyn Error>> {
    let pair_zero_input = cyclic_step_artifact("step_00000000_input", '1');
    let pair_zero_target = cyclic_step_artifact("step_00000000_target", '2');
    let (pair_one_input_digit, pair_one_target_digit) = match spec.pairs {
        PairSetShape::Distinct => ('3', '4'),
        PairSetShape::DuplicateIdentity => ('1', '2'),
    };
    let pair_one_input = cyclic_step_artifact("step_00000001_input", pair_one_input_digit);
    let pair_one_target = cyclic_step_artifact("step_00000001_target", pair_one_target_digit);
    let control = ArtifactReference::new(
        "train_sequence_control".into(),
        "kamerton:engine_protocol:1.0".into(),
        "application/json".into(),
        "train_sequence_control.json".into(),
        "64".into(),
        hex_digest('e'),
    );
    let (step_input, step_target) = if spec.step_ordinal == "00000001" {
        (&pair_one_input, &pair_one_target)
    } else {
        (&pair_zero_input, &pair_zero_target)
    };
    let mut steps = vec![train_step_json(
        spec.step_ordinal,
        step_input,
        step_target,
        "0.5",
        spec.incoming_digit,
        spec.outgoing_digit,
    )];
    if matches!(spec.records, InlineRecordShape::MultipleRecords) {
        steps.push(train_step_json(
            "00000001",
            &pair_one_input,
            &pair_one_target,
            "0.5",
            'd',
            spec.outgoing_digit,
        ));
    }
    let values = base_report(
        "train",
        vec![
            control,
            pair_zero_input,
            pair_zero_target,
            pair_one_input,
            pair_one_target,
        ],
        steps,
        spec.completed,
    );
    let bytes = serialize_report(&EngineReport::new(values))?;
    SuccessfulProducerReport::decode(&bytes).map_err(|error| format!("{error:?}").into())
}

#[test]
fn should_accept_valid_cyclic_train_producer_provenance_for_single_and_wrapped_steps()
-> Result<(), Box<dyn Error>> {
    // Given: cyclic K=2 producer reports for completed=1 (pair 0) and completed=6 (wrapped pair 1).
    let single = cyclic_train_report(CyclicReportSpec {
        completed: "1",
        step_ordinal: "00000000",
        incoming_digit: 'a',
        outgoing_digit: 'c',
        pairs: PairSetShape::Distinct,
        records: InlineRecordShape::SingleFinal,
    })?;
    let wrapped = cyclic_train_report(CyclicReportSpec {
        completed: "6",
        step_ordinal: "00000001",
        incoming_digit: 'b',
        outgoing_digit: 'c',
        pairs: PairSetShape::Distinct,
        records: InlineRecordShape::SingleFinal,
    })?;

    // When: shared contract provenance validation inspects both reports.
    let single_after = validate_update_provenance(&single).map_err(|error| format!("{error:?}"))?;
    let wrapped_after =
        validate_update_provenance(&wrapped).map_err(|error| format!("{error:?}"))?;

    // Then: both validate and return the published after side with the exact update counts.
    assert_eq!(single_after.string_member("update_count"), Some("1"));
    assert_eq!(wrapped_after.string_member("update_count"), Some("6"));
    Ok(())
}

#[rstest]
#[case::wrong_wrapped_ordinal(
    "6",
    "00000000",
    'b',
    'c',
    PairSetShape::Distinct,
    InlineRecordShape::SingleFinal,
    "train step evidence is not a contiguous advancing generation chain"
)]
#[case::multi_step_reuses_before_generation(
    "6",
    "00000001",
    'a',
    'c',
    PairSetShape::Distinct,
    InlineRecordShape::SingleFinal,
    "cyclic train producer inline transition is not contiguous or source-bound"
)]
#[case::duplicate_pair_identity(
    "4",
    "00000001",
    'b',
    'c',
    PairSetShape::DuplicateIdentity,
    InlineRecordShape::SingleFinal,
    "cyclic train request repeats an (input, target) pair identity"
)]
#[case::multiple_inline_records(
    "4",
    "00000001",
    'b',
    'c',
    PairSetShape::Distinct,
    InlineRecordShape::MultipleRecords,
    "cyclic train producer must carry exactly one final inline transition"
)]
fn should_refuse_invalid_cyclic_train_producer_provenance_when_validated(
    #[case] completed: &str,
    #[case] step_ordinal: &str,
    #[case] incoming_digit: char,
    #[case] outgoing_digit: char,
    #[case] pairs: PairSetShape,
    #[case] records: InlineRecordShape,
    #[case] expected_reason: &'static str,
) -> Result<(), Box<dyn Error>> {
    // Given: a decoded cyclic train producer report violating one cyclic lineage invariant.
    let report = cyclic_train_report(CyclicReportSpec {
        completed,
        step_ordinal,
        incoming_digit,
        outgoing_digit,
        pairs,
        records,
    })?;

    // When: contract update provenance validation inspects the cyclic report.
    let observed = validate_update_provenance(&report);

    // Then: validation refuses with Unbound and the exact cyclic lineage reason.
    assert_eq!(
        observed,
        Err(SuccessfulProducerReportDecodeError::Unbound(
            expected_reason
        ))
    );
    Ok(())
}

#[derive(Clone, Copy)]
enum DirectDefect {
    BadControlMedia,
    BadStepRole,
    BadStepFormat,
    GapOrdinal,
    IncompletePair,
    ZeroCompleted,
    ExcessCompleted,
    EmptySteps,
    OutgoingMismatch,
    SameGeneration,
    SingleIncomingMismatch,
    NonBinary32Loss,
    NonNumericLoss,
    NonCanonicalCount,
}

fn direct_side(
    generation_digit: char,
    update_count: &str,
) -> super::super::super::ProtocolJsonValue {
    use super::super::super::snapshot_json::{object, string};
    object(vec![
        (
            "parameter_generation_id",
            string(hex_digest(generation_digit)),
        ),
        ("update_count", string(update_count)),
    ])
}

fn apply_input_defect(
    defect: DirectDefect,
    control: &mut ArtifactReference,
    inputs: &mut Vec<ArtifactReference>,
) -> bool {
    match defect {
        DirectDefect::BadControlMedia => {
            *control = cyclic_step_artifact("train_sequence_control", 'e');
        }
        DirectDefect::BadStepRole => inputs.push(cyclic_step_artifact("step_0_input", '9')),
        DirectDefect::BadStepFormat => {
            inputs[0] = ArtifactReference::new(
                "step_00000000_input".into(),
                "kamerton:engine_protocol:1.0".into(),
                "application/json".into(),
                "step_00000000_input.json".into(),
                "16".into(),
                hex_digest('1'),
            );
        }
        DirectDefect::GapOrdinal => inputs.retain(|a| !a.name().starts_with("step_00000001_")),
        DirectDefect::IncompletePair => inputs.retain(|a| a.name() != "step_00000002_target"),
        _ => return false,
    }
    true
}

fn apply_lineage_defect(
    defect: DirectDefect,
    inputs: &[ArtifactReference],
    before: &mut super::super::super::ProtocolJsonValue,
    after: &mut super::super::super::ProtocolJsonValue,
    steps: &mut Vec<super::super::super::ProtocolJsonValue>,
) {
    use super::super::super::snapshot_json::{object, string};
    match defect {
        DirectDefect::ZeroCompleted => {
            *before = direct_side('a', "5");
            *after = direct_side('c', "5");
        }
        DirectDefect::ExcessCompleted => *after = direct_side('c', "2147483648"),
        DirectDefect::EmptySteps => steps.clear(),
        DirectDefect::SingleIncomingMismatch => *after = direct_side('c', "1"),
        DirectDefect::NonCanonicalCount => {
            *before = object(vec![
                ("parameter_generation_id", string(hex_digest('a'))),
                ("update_count", string("00")),
            ]);
        }
        other => apply_step_defect(other, inputs, steps),
    }
}

fn apply_step_defect(
    defect: DirectDefect,
    inputs: &[ArtifactReference],
    steps: &mut [super::super::super::ProtocolJsonValue],
) {
    use super::super::super::{ProtocolJsonValue, snapshot_json::string};
    match defect {
        DirectDefect::OutgoingMismatch => {
            steps[0] = train_step_json("00000000", &inputs[0], &inputs[1], "0.5", 'b', 'd');
        }
        DirectDefect::SameGeneration => {
            steps[0] = train_step_json("00000000", &inputs[0], &inputs[1], "0.5", 'c', 'c');
        }
        DirectDefect::NonBinary32Loss => {
            steps[0] = train_step_json(
                "00000000",
                &inputs[0],
                &inputs[1],
                "0.10000000000000001",
                'b',
                'c',
            );
        }
        DirectDefect::NonNumericLoss => {
            let mut members = steps[0].object_members().unwrap_or(&[]).to_vec();
            for (key, value) in &mut members {
                if key.as_ref() == "loss" {
                    *value = string("0.5");
                }
            }
            steps[0] = ProtocolJsonValue::Object(members.into_boxed_slice());
        }
        _ => {}
    }
}

#[rstest]
#[case::bad_control_media(
    DirectDefect::BadControlMedia,
    SuccessfulProducerReportDecodeError::Unbound("train sequence control contract/media differs")
)]
#[case::bad_step_role(
    DirectDefect::BadStepRole,
    SuccessfulProducerReportDecodeError::Unbound("invalid train step role")
)]
#[case::bad_step_format(
    DirectDefect::BadStepFormat,
    SuccessfulProducerReportDecodeError::Unbound("train step input must be TensorPack")
)]
#[case::gap_ordinal(
    DirectDefect::GapOrdinal,
    SuccessfulProducerReportDecodeError::Unbound(
        "train steps require one input and target per contiguous ordinal"
    )
)]
#[case::incomplete_pair(
    DirectDefect::IncompletePair,
    SuccessfulProducerReportDecodeError::Unbound(
        "train steps require one input and target per contiguous ordinal"
    )
)]
#[case::zero_completed(
    DirectDefect::ZeroCompleted,
    SuccessfulProducerReportDecodeError::Unbound(
        "cyclic train producer update count is outside session bounds"
    )
)]
#[case::excess_completed(
    DirectDefect::ExcessCompleted,
    SuccessfulProducerReportDecodeError::Unbound(
        "cyclic train producer update count is outside session bounds"
    )
)]
#[case::empty_steps(
    DirectDefect::EmptySteps,
    SuccessfulProducerReportDecodeError::Unbound(
        "cyclic train producer must carry exactly one final inline transition"
    )
)]
#[case::outgoing_mismatch(
    DirectDefect::OutgoingMismatch,
    SuccessfulProducerReportDecodeError::Unbound(
        "train step evidence does not end at the published generation"
    )
)]
#[case::same_generation(
    DirectDefect::SameGeneration,
    SuccessfulProducerReportDecodeError::Unbound(
        "cyclic train producer inline transition is not contiguous or source-bound"
    )
)]
#[case::single_incoming_mismatch(
    DirectDefect::SingleIncomingMismatch,
    SuccessfulProducerReportDecodeError::Unbound(
        "cyclic train producer inline transition is not contiguous or source-bound"
    )
)]
#[case::non_binary32_loss(
    DirectDefect::NonBinary32Loss,
    SuccessfulProducerReportDecodeError::Unbound("train step loss is not exact binary32")
)]
#[case::non_numeric_loss(
    DirectDefect::NonNumericLoss,
    SuccessfulProducerReportDecodeError::Malformed("train step loss is not numeric")
)]
#[case::non_canonical_count(
    DirectDefect::NonCanonicalCount,
    SuccessfulProducerReportDecodeError::Malformed(
        "update count is not a canonical decimal string"
    )
)]
fn should_refuse_every_planted_cyclic_defect_in_shared_validator(
    #[case] defect: DirectDefect,
    #[case] expected: SuccessfulProducerReportDecodeError,
) {
    // Given: a valid K=3 cyclic update transition with one planted protocol or lineage defect.
    let mut control = ArtifactReference::new(
        "train_sequence_control".into(),
        "kamerton:engine_protocol:1.0".into(),
        "application/json".into(),
        "train_sequence_control.json".into(),
        "64".into(),
        hex_digest('e'),
    );
    let mut inputs = vec![
        cyclic_step_artifact("step_00000000_input", '1'),
        cyclic_step_artifact("step_00000000_target", '2'),
        cyclic_step_artifact("step_00000001_input", '3'),
        cyclic_step_artifact("step_00000001_target", '4'),
        cyclic_step_artifact("step_00000002_input", '5'),
        cyclic_step_artifact("step_00000002_target", '6'),
    ];
    let mut before = direct_side('a', "0");
    let mut after = direct_side('c', "7");
    let mut steps = vec![train_step_json(
        "00000000", &inputs[0], &inputs[1], "0.5", 'b', 'c',
    )];
    if !apply_input_defect(defect, &mut control, &mut inputs) {
        apply_lineage_defect(defect, &inputs, &mut before, &mut after, &mut steps);
    }
    // When: the single shared cyclic validator checks the tampered provenance.
    let observed = super::validate_cyclic_train_updates(&inputs, &steps, &before, &after, &control);
    // Then: every defect refuses with its exact Malformed or Unbound error variant.
    assert_eq!(observed, Err(expected));
}
