//! Update-provenance and train-step lineage refusal tests for decoded producer reports.

use std::error::Error;

use rstest::rstest;

use super::super::producer_report::when_producer_report_is_validated_tests::{
    artifact, base_report, hex_digest, provenance_json, train_step_json,
};
use super::super::{
    EngineReport, EngineReportValues, ProtocolJsonValue, SuccessfulProducerReport,
    SuccessfulProducerReportDecodeError, serialize_report,
};
use super::validate_update_provenance;

fn decode_report(values: EngineReportValues) -> Result<SuccessfulProducerReport, Box<dyn Error>> {
    let bytes = serialize_report(&EngineReport::new(values))?;
    SuccessfulProducerReport::decode(&bytes).map_err(|error| format!("{error:?}").into())
}

enum EvidenceDefect {
    MissingSourceConfiguration,
    NoncanonicalUpdateCount,
    WrongUpdateCount,
    UnboundOutputArtifact,
    NonAdvancingGeneration,
    MismatchedFreezeSelection,
    ExtraTrainStepsOnTrainStep,
}

enum TrainLineageDefect {
    EmptyTrainSteps,
    InexactBinary32Loss,
    BrokenGenerationChainEnd,
    MismatchedBatchInput,
    NonContiguousStepOrdinal,
    InvalidStepOrdinalSpelling,
    EmptyStepObject,
    NonNumericStepLoss,
}

enum UpdateProvenanceDefect {
    Evidence(EvidenceDefect),
    TrainLineage(TrainLineageDefect),
}

fn build_evidence_defect_report(
    defect: EvidenceDefect,
) -> Result<SuccessfulProducerReport, Box<dyn Error>> {
    match defect {
        EvidenceDefect::MissingSourceConfiguration => {
            let mut values = base_report("train-step", Vec::new(), Vec::new(), "1");
            values.provenance =
                provenance_json(ProtocolJsonValue::Null, Vec::new(), ProtocolJsonValue::Null);
            decode_report(values)
        }
        EvidenceDefect::NoncanonicalUpdateCount => {
            decode_report(base_report("train-step", Vec::new(), Vec::new(), "01"))
        }
        EvidenceDefect::WrongUpdateCount => {
            decode_report(base_report("train-step", Vec::new(), Vec::new(), "2"))
        }
        EvidenceDefect::UnboundOutputArtifact => {
            let mut values = base_report("train-step", Vec::new(), Vec::new(), "1");
            values.outputs = vec![
                artifact("next_optimizer_state", 'f'),
                artifact("next_optimizer_state_tensorpack", '7'),
                artifact("next_parameters", '8'),
                artifact("next_neuron_reset_ledger", '9'),
            ]
            .into();
            decode_report(values)
        }
        EvidenceDefect::NonAdvancingGeneration => {
            let valid = base_report("train-step", Vec::new(), Vec::new(), "1");
            let serialized = serialize_report(&EngineReport::new(valid))?;
            let unchanged_generation_bytes = std::str::from_utf8(&serialized)?
                .replacen(
                    &format!("\"parameter_generation_id\":\"{}\"", hex_digest('c')),
                    &format!("\"parameter_generation_id\":\"{}\"", hex_digest('a')),
                    1,
                )
                .into_bytes();
            SuccessfulProducerReport::decode(&unchanged_generation_bytes)
                .map_err(|error| format!("{error:?}").into())
        }
        EvidenceDefect::MismatchedFreezeSelection => {
            let mut values = base_report("train-step", Vec::new(), Vec::new(), "1");
            values.inputs[4] = artifact("freeze_selection", 'f');
            decode_report(values)
        }
        EvidenceDefect::ExtraTrainStepsOnTrainStep => {
            let step_zero_input = artifact("step_00000000_input", '1');
            let step_zero_target = artifact("step_00000000_target", '2');
            decode_report(base_report(
                "train-step",
                Vec::new(),
                vec![train_step_json(
                    "00000000",
                    &step_zero_input,
                    &step_zero_target,
                    "0.5",
                    'a',
                    'c',
                )],
                "1",
            ))
        }
    }
}

fn single_step_train_report(
    input_digit: char,
    ordinal: &str,
    loss: &str,
    outgoing_digit: char,
) -> EngineReportValues {
    let declared_input = artifact("step_00000000_input", input_digit);
    let step_zero_input = artifact("step_00000000_input", '1');
    let step_zero_target = artifact("step_00000000_target", '2');
    base_report(
        "train",
        vec![declared_input, step_zero_target.clone()],
        vec![train_step_json(
            ordinal,
            &step_zero_input,
            &step_zero_target,
            loss,
            'a',
            outgoing_digit,
        )],
        "1",
    )
}

fn non_numeric_loss_report() -> EngineReportValues {
    let step_zero_input = artifact("step_00000000_input", '1');
    let step_zero_target = artifact("step_00000000_target", '2');
    let mut step = train_step_json(
        "00000000",
        &step_zero_input,
        &step_zero_target,
        "0.5",
        'a',
        'c',
    );
    if let ProtocolJsonValue::Object(ref mut members) = step {
        for (name, value) in members.iter_mut() {
            if name.as_ref() == "loss" {
                *value = ProtocolJsonValue::String("0.5".into());
            }
        }
    }
    base_report(
        "train",
        vec![step_zero_input, step_zero_target],
        vec![step],
        "1",
    )
}

fn build_train_lineage_defect_report(
    defect: TrainLineageDefect,
) -> Result<SuccessfulProducerReport, Box<dyn Error>> {
    let values = match defect {
        TrainLineageDefect::EmptyTrainSteps => base_report("train", Vec::new(), Vec::new(), "1"),
        TrainLineageDefect::InexactBinary32Loss => {
            single_step_train_report('1', "00000000", "0.1", 'c')
        }
        TrainLineageDefect::BrokenGenerationChainEnd => {
            single_step_train_report('1', "00000000", "0.5", 'b')
        }
        TrainLineageDefect::MismatchedBatchInput => {
            single_step_train_report('f', "00000000", "0.5", 'c')
        }
        TrainLineageDefect::NonContiguousStepOrdinal => {
            single_step_train_report('1', "00000001", "0.5", 'c')
        }
        TrainLineageDefect::InvalidStepOrdinalSpelling => {
            single_step_train_report('1', "not8digs", "0.5", 'c')
        }
        TrainLineageDefect::EmptyStepObject => base_report(
            "train",
            vec![
                artifact("step_00000000_input", '1'),
                artifact("step_00000000_target", '2'),
            ],
            vec![ProtocolJsonValue::Object(Vec::new().into())],
            "1",
        ),
        TrainLineageDefect::NonNumericStepLoss => non_numeric_loss_report(),
    };
    decode_report(values)
}

fn build_defect_report(
    defect: UpdateProvenanceDefect,
) -> Result<SuccessfulProducerReport, Box<dyn Error>> {
    match defect {
        UpdateProvenanceDefect::Evidence(evidence) => build_evidence_defect_report(evidence),
        UpdateProvenanceDefect::TrainLineage(lineage) => build_train_lineage_defect_report(lineage),
    }
}

#[rstest]
#[case::missing_source_configuration(
    UpdateProvenanceDefect::Evidence(EvidenceDefect::MissingSourceConfiguration),
    SuccessfulProducerReportDecodeError::Malformed("update producer source configuration absent")
)]
#[case::noncanonical_update_count(
    UpdateProvenanceDefect::Evidence(EvidenceDefect::NoncanonicalUpdateCount),
    SuccessfulProducerReportDecodeError::Malformed(
        "update count is not a canonical decimal string"
    )
)]
#[case::wrong_update_count(
    UpdateProvenanceDefect::Evidence(EvidenceDefect::WrongUpdateCount),
    SuccessfulProducerReportDecodeError::Unbound(
        "update evidence does not record the producer's updates of its freeze selection"
    )
)]
#[case::unbound_output_artifact(
    UpdateProvenanceDefect::Evidence(EvidenceDefect::UnboundOutputArtifact),
    SuccessfulProducerReportDecodeError::Unbound(
        "update evidence side does not bind the report's state"
    )
)]
#[case::non_advancing_generation(
    UpdateProvenanceDefect::Evidence(EvidenceDefect::NonAdvancingGeneration),
    SuccessfulProducerReportDecodeError::Unbound("update evidence generation did not advance")
)]
#[case::mismatched_freeze_selection(
    UpdateProvenanceDefect::Evidence(EvidenceDefect::MismatchedFreezeSelection),
    SuccessfulProducerReportDecodeError::Unbound(
        "update evidence does not record the producer's updates of its freeze selection"
    )
)]
#[case::extra_train_steps_on_train_step(
    UpdateProvenanceDefect::Evidence(EvidenceDefect::ExtraTrainStepsOnTrainStep),
    SuccessfulProducerReportDecodeError::Malformed("only train carries train_steps")
)]
#[case::empty_train_steps(
    UpdateProvenanceDefect::TrainLineage(TrainLineageDefect::EmptyTrainSteps),
    SuccessfulProducerReportDecodeError::Malformed("train requires nonempty step evidence")
)]
#[case::inexact_binary32_loss(
    UpdateProvenanceDefect::TrainLineage(TrainLineageDefect::InexactBinary32Loss),
    SuccessfulProducerReportDecodeError::Unbound("train step loss is not exact binary32")
)]
#[case::broken_generation_chain_end(
    UpdateProvenanceDefect::TrainLineage(TrainLineageDefect::BrokenGenerationChainEnd),
    SuccessfulProducerReportDecodeError::Unbound(
        "train step evidence does not end at the published generation"
    )
)]
#[case::mismatched_batch_input(
    UpdateProvenanceDefect::TrainLineage(TrainLineageDefect::MismatchedBatchInput),
    SuccessfulProducerReportDecodeError::Unbound(
        "train step evidence does not bind its batch inputs"
    )
)]
#[case::non_contiguous_step_ordinal(
    UpdateProvenanceDefect::TrainLineage(TrainLineageDefect::NonContiguousStepOrdinal),
    SuccessfulProducerReportDecodeError::Unbound(
        "train step evidence is not a contiguous advancing generation chain"
    )
)]
#[case::invalid_step_ordinal_spelling(
    UpdateProvenanceDefect::TrainLineage(TrainLineageDefect::InvalidStepOrdinalSpelling),
    SuccessfulProducerReportDecodeError::Malformed("train step ordinal spelling is invalid")
)]
#[case::empty_step_object(
    UpdateProvenanceDefect::TrainLineage(TrainLineageDefect::EmptyStepObject),
    SuccessfulProducerReportDecodeError::Malformed("train step evidence is not the closed object")
)]
#[case::non_numeric_step_loss(
    UpdateProvenanceDefect::TrainLineage(TrainLineageDefect::NonNumericStepLoss),
    SuccessfulProducerReportDecodeError::Malformed("train step loss is not numeric")
)]
fn should_refuse_invalid_or_contradictory_update_provenance_when_validated(
    #[case] defect: UpdateProvenanceDefect,
    #[case] expected_error: SuccessfulProducerReportDecodeError,
) -> Result<(), Box<dyn Error>> {
    // Given: a decoded successful producer report violating one provenance or lineage law.
    let report = build_defect_report(defect)?;

    // When: update provenance validation inspects the decoded report.
    let observed = validate_update_provenance(&report);

    // Then: validation returns the exact refusal class and reason for that violation.
    assert_eq!(observed, Err(expected_error));
    Ok(())
}
