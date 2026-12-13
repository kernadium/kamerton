//! Closed successful producer-report decoding tests and shared report builders.

use std::error::Error;

use rstest::rstest;

use super::super::{
    ArtifactContentIdentity, ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineReport,
    EngineReportValues, ProtocolJsonValue, SUCCESS_EXIT_CODE, SUCCESS_STATUS,
    canonicalize_protocol_json, educational_fp32_execution, serialize_report,
    validate_update_provenance,
};
use super::{SuccessfulProducerReport, SuccessfulProducerReportDecodeError};

pub(in super::super) fn hex_digest(digit: char) -> Box<str> {
    std::iter::repeat_n(digit, 64).collect::<String>().into()
}

pub(in super::super) fn artifact(name: &str, digit: char) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        "kamerton:tensorpack:1.0".into(),
        "application/vnd.kamerton.tensorpack".into(),
        format!("{name}.bin").into(),
        "16".into(),
        hex_digest(digit),
    )
}

fn string_entry(key: &str, value: impl Into<Box<str>>) -> (Box<str>, ProtocolJsonValue) {
    (key.into(), ProtocolJsonValue::String(value.into()))
}

fn content_identity_json(reference: &ArtifactReference) -> ProtocolJsonValue {
    let identity = ArtifactContentIdentity::of(reference);
    ProtocolJsonValue::Object(
        vec![
            string_entry("byte_count", identity.byte_count),
            string_entry("contract_id", identity.contract_id),
            string_entry("media_type", identity.media_type),
            string_entry("name", identity.name),
            string_entry("sha256", identity.sha256),
        ]
        .into(),
    )
}

struct StateArtifacts<'artifact> {
    optimizer_state: &'artifact ArtifactReference,
    optimizer_state_tensorpack: &'artifact ArtifactReference,
    parameters: &'artifact ArtifactReference,
    neuron_reset_ledger: &'artifact ArtifactReference,
}

fn evidence_side(
    artifacts: StateArtifacts<'_>,
    generation_digit: char,
    update_count: &str,
) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![
            (
                "neuron_reset_ledger".into(),
                content_identity_json(artifacts.neuron_reset_ledger),
            ),
            (
                "optimizer_state".into(),
                content_identity_json(artifacts.optimizer_state),
            ),
            (
                "optimizer_state_tensorpack".into(),
                content_identity_json(artifacts.optimizer_state_tensorpack),
            ),
            string_entry("parameter_generation_id", hex_digest(generation_digit)),
            (
                "parameters".into(),
                content_identity_json(artifacts.parameters),
            ),
            string_entry("update_count", update_count),
        ]
        .into(),
    )
}

pub(in super::super) fn train_step_json(
    ordinal: &str,
    input: &ArtifactReference,
    target: &ArtifactReference,
    loss: &str,
    incoming_digit: char,
    outgoing_digit: char,
) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![
            string_entry(
                "incoming_parameter_generation_id",
                hex_digest(incoming_digit),
            ),
            (
                "input_artifact_identity".into(),
                content_identity_json(input),
            ),
            ("loss".into(), ProtocolJsonValue::Number(loss.into())),
            string_entry(
                "outgoing_parameter_generation_id",
                hex_digest(outgoing_digit),
            ),
            string_entry("step_ordinal", ordinal),
            (
                "target_artifact_identity".into(),
                content_identity_json(target),
            ),
        ]
        .into(),
    )
}

pub(in super::super) fn provenance_json(
    source_configuration: ProtocolJsonValue,
    train_steps: Vec<ProtocolJsonValue>,
    update_evidence: ProtocolJsonValue,
) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![
            ("selftest".into(), ProtocolJsonValue::Null),
            (
                "snapshots".into(),
                ProtocolJsonValue::Array(Vec::new().into()),
            ),
            (
                "source_state_configuration_sha256".into(),
                source_configuration,
            ),
            (
                "train_steps".into(),
                ProtocolJsonValue::Array(train_steps.into()),
            ),
            ("update_evidence".into(), update_evidence),
        ]
        .into(),
    )
}

fn update_evidence_json(
    before_artifacts: StateArtifacts<'_>,
    after_artifacts: StateArtifacts<'_>,
    freeze_selection: &ArtifactReference,
    after_update_count: &str,
) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![
            (
                "after".into(),
                evidence_side(after_artifacts, 'c', after_update_count),
            ),
            ("before".into(), evidence_side(before_artifacts, 'a', "0")),
            (
                "freeze_selection_artifact_identity".into(),
                content_identity_json(freeze_selection),
            ),
        ]
        .into(),
    )
}

pub(in super::super) fn base_report(
    verb: &str,
    extra_inputs: Vec<ArtifactReference>,
    train_steps: Vec<ProtocolJsonValue>,
    after_update_count: &str,
) -> EngineReportValues {
    let optimizer_state_input = artifact("optimizer_state", '1');
    let tensorpack_input = artifact("optimizer_state_tensorpack", '2');
    let parameters_input = artifact("parameters", '3');
    let ledger_input = artifact("neuron_reset_ledger", '4');
    let freeze_selection_input = artifact("freeze_selection", '5');
    let optimizer_state_output = artifact("next_optimizer_state", '6');
    let tensorpack_output = artifact("next_optimizer_state_tensorpack", '7');
    let parameters_output = artifact("next_parameters", '8');
    let ledger_output = artifact("next_neuron_reset_ledger", '9');
    let evidence = update_evidence_json(
        StateArtifacts {
            optimizer_state: &optimizer_state_input,
            optimizer_state_tensorpack: &tensorpack_input,
            parameters: &parameters_input,
            neuron_reset_ledger: &ledger_input,
        },
        StateArtifacts {
            optimizer_state: &optimizer_state_output,
            optimizer_state_tensorpack: &tensorpack_output,
            parameters: &parameters_output,
            neuron_reset_ledger: &ledger_output,
        },
        &freeze_selection_input,
        after_update_count,
    );
    let mut inputs = vec![
        optimizer_state_input,
        tensorpack_input,
        parameters_input,
        ledger_input,
        freeze_selection_input,
    ];
    inputs.extend(extra_inputs);
    let execution = educational_fp32_execution();
    EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "req-1".into(),
        request_sha256: hex_digest('d'),
        verb: verb.into(),
        status: SUCCESS_STATUS.into(),
        exit_code: SUCCESS_EXIT_CODE,
        requested_execution: execution.clone(),
        resolved_execution: execution,
        inputs: inputs.into(),
        outputs: vec![
            optimizer_state_output,
            tensorpack_output,
            parameters_output,
            ledger_output,
        ]
        .into(),
        refusal: None,
        error: None,
        capabilities: None,
        provenance: provenance_json(
            ProtocolJsonValue::String(hex_digest('e')),
            train_steps,
            evidence,
        ),
    }
}

enum EnvelopeDefect {
    InvalidJson,
    NonObjectRoot,
    TrailingSpace,
    WrongContractId,
    InvalidRequestDigest,
    ExtraTopLevelField,
}

enum MemberDefect {
    FailedStatus,
    DuplicateInputRole,
    NullProvenance,
    InvalidSourceDigest,
    IncompleteProvenanceMembers,
    WrongSelftestMemberType,
}

enum ReportDecodeDefect {
    Envelope(EnvelopeDefect),
    Member(MemberDefect),
}

fn envelope_defect_bytes(defect: EnvelopeDefect) -> Result<Vec<u8>, Box<dyn Error>> {
    let valid_values = base_report("train-step", Vec::new(), Vec::new(), "1");
    match defect {
        EnvelopeDefect::InvalidJson => Ok(b"not-json".to_vec()),
        EnvelopeDefect::NonObjectRoot => Ok(b"[]".to_vec()),
        EnvelopeDefect::TrailingSpace => {
            let mut bytes = serialize_report(&EngineReport::new(valid_values))?;
            bytes.push(b' ');
            Ok(bytes)
        }
        EnvelopeDefect::WrongContractId => {
            let mut mutated = valid_values;
            mutated.contract_id = "kamerton:engine_protocol:0.9".into();
            Ok(serialize_report(&EngineReport::new(mutated))?)
        }
        EnvelopeDefect::InvalidRequestDigest => {
            let mut mutated = valid_values;
            mutated.request_sha256 = "NOT_HEX".into();
            Ok(serialize_report(&EngineReport::new(mutated))?)
        }
        EnvelopeDefect::ExtraTopLevelField => {
            let canonical = serialize_report(&EngineReport::new(valid_values))?;
            let mut parsed = super::super::parse_json(&canonical)?;
            if let ProtocolJsonValue::Object(ref mut members) = parsed {
                let mut extended = members.to_vec();
                extended.push(("extra_field".into(), ProtocolJsonValue::Null));
                *members = extended.into();
            }
            Ok(canonicalize_protocol_json(&parsed)?)
        }
    }
}

fn member_defect_bytes(defect: MemberDefect) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut mutated = base_report("train-step", Vec::new(), Vec::new(), "1");
    match defect {
        MemberDefect::FailedStatus => {
            mutated.status = "failed".into();
            mutated.exit_code = 1;
        }
        MemberDefect::DuplicateInputRole => {
            mutated.inputs = vec![artifact("parameters", '1'), artifact("parameters", '2')].into();
        }
        MemberDefect::NullProvenance => {
            mutated.provenance = ProtocolJsonValue::Null;
        }
        MemberDefect::InvalidSourceDigest => {
            mutated.provenance = provenance_json(
                ProtocolJsonValue::String("bad-digest".into()),
                Vec::new(),
                ProtocolJsonValue::Null,
            );
        }
        MemberDefect::IncompleteProvenanceMembers => {
            mutated.provenance = ProtocolJsonValue::Object(
                vec![("selftest".into(), ProtocolJsonValue::Null)].into(),
            );
        }
        MemberDefect::WrongSelftestMemberType => {
            let mut provenance =
                provenance_json(ProtocolJsonValue::Null, Vec::new(), ProtocolJsonValue::Null);
            if let ProtocolJsonValue::Object(ref mut members) = provenance {
                members[0].1 = ProtocolJsonValue::Boolean(true);
            }
            mutated.provenance = provenance;
        }
    }
    Ok(serialize_report(&EngineReport::new(mutated))?)
}

fn build_defect_bytes(defect: ReportDecodeDefect) -> Result<Vec<u8>, Box<dyn Error>> {
    match defect {
        ReportDecodeDefect::Envelope(envelope) => envelope_defect_bytes(envelope),
        ReportDecodeDefect::Member(member) => member_defect_bytes(member),
    }
}

#[test]
fn should_decode_and_validate_train_step_and_multi_step_train_reports_when_bindings_are_exact()
-> Result<(), Box<dyn Error>> {
    // Given: canonical successful reports for one single-step update and one two-step train chain.
    let single_step_bytes = serialize_report(&EngineReport::new(base_report(
        "train-step",
        Vec::new(),
        Vec::new(),
        "1",
    )))?;
    let step_zero_input = artifact("step_00000000_input", '1');
    let step_zero_target = artifact("step_00000000_target", '2');
    let step_one_input = artifact("step_00000001_input", '3');
    let step_one_target = artifact("step_00000001_target", '4');
    let train_steps = vec![
        train_step_json(
            "00000000",
            &step_zero_input,
            &step_zero_target,
            "0.5",
            'a',
            'b',
        ),
        train_step_json(
            "00000001",
            &step_one_input,
            &step_one_target,
            "0.25",
            'b',
            'c',
        ),
    ];
    let train_bytes = serialize_report(&EngineReport::new(base_report(
        "train",
        vec![
            step_zero_input,
            step_zero_target,
            step_one_input,
            step_one_target,
        ],
        train_steps,
        "2",
    )))?;

    // When: both producer reports are decoded and checked by update provenance validation.
    let single_step_report = SuccessfulProducerReport::decode(&single_step_bytes)
        .map_err(|error| format!("{error:?}"))?;
    let train_report =
        SuccessfulProducerReport::decode(&train_bytes).map_err(|error| format!("{error:?}"))?;
    let single_step_after =
        validate_update_provenance(&single_step_report).map_err(|error| format!("{error:?}"))?;
    let train_after =
        validate_update_provenance(&train_report).map_err(|error| format!("{error:?}"))?;

    // Then: report accessors and validated `after` evidence sides match the serialized contract.
    assert_eq!(single_step_report.verb(), "train-step");
    assert_eq!(
        single_step_report.requested_execution(),
        &educational_fp32_execution()
    );
    assert_eq!(
        single_step_report.resolved_execution(),
        &educational_fp32_execution()
    );
    assert_eq!(single_step_after.string_member("update_count"), Some("1"));
    assert_eq!(train_report.verb(), "train");
    assert_eq!(train_after.string_member("update_count"), Some("2"));
    Ok(())
}

#[rstest]
#[case::invalid_json(
    ReportDecodeDefect::Envelope(EnvelopeDefect::InvalidJson),
    SuccessfulProducerReportDecodeError::Malformed("report is not JSON")
)]
#[case::non_object_root(
    ReportDecodeDefect::Envelope(EnvelopeDefect::NonObjectRoot),
    SuccessfulProducerReportDecodeError::Malformed("report must be a JSON object")
)]
#[case::trailing_space(
    ReportDecodeDefect::Envelope(EnvelopeDefect::TrailingSpace),
    SuccessfulProducerReportDecodeError::Malformed("report bytes are not canonical protocol JSON")
)]
#[case::wrong_contract_id(
    ReportDecodeDefect::Envelope(EnvelopeDefect::WrongContractId),
    SuccessfulProducerReportDecodeError::Malformed("report field is invalid")
)]
#[case::invalid_request_digest(
    ReportDecodeDefect::Envelope(EnvelopeDefect::InvalidRequestDigest),
    SuccessfulProducerReportDecodeError::Malformed(
        "producer request digest or exit code is malformed"
    )
)]
#[case::extra_top_level_field(
    ReportDecodeDefect::Envelope(EnvelopeDefect::ExtraTopLevelField),
    SuccessfulProducerReportDecodeError::Malformed("report carries an unknown field")
)]
#[case::failed_status(
    ReportDecodeDefect::Member(MemberDefect::FailedStatus),
    SuccessfulProducerReportDecodeError::Unbound(
        "producer report is not one closed successful report"
    )
)]
#[case::duplicate_input_role(
    ReportDecodeDefect::Member(MemberDefect::DuplicateInputRole),
    SuccessfulProducerReportDecodeError::Malformed("report binds one artifact role twice")
)]
#[case::null_provenance(
    ReportDecodeDefect::Member(MemberDefect::NullProvenance),
    SuccessfulProducerReportDecodeError::Malformed("provenance must be an object")
)]
#[case::invalid_source_digest(
    ReportDecodeDefect::Member(MemberDefect::InvalidSourceDigest),
    SuccessfulProducerReportDecodeError::Malformed(
        "producer source configuration is not a digest"
    )
)]
#[case::incomplete_provenance_members(
    ReportDecodeDefect::Member(MemberDefect::IncompleteProvenanceMembers),
    SuccessfulProducerReportDecodeError::Malformed(
        "provenance does not carry exactly the closed members"
    )
)]
#[case::wrong_selftest_member_type(
    ReportDecodeDefect::Member(MemberDefect::WrongSelftestMemberType),
    SuccessfulProducerReportDecodeError::Malformed("producer provenance member has wrong type")
)]
fn should_refuse_malformed_or_unsuccessful_producer_reports_when_decoded(
    #[case] defect: ReportDecodeDefect,
    #[case] expected_error: SuccessfulProducerReportDecodeError,
) -> Result<(), Box<dyn Error>> {
    // Given: producer-report bytes mutated with one isolated envelope, member, or status defect.
    let bytes = build_defect_bytes(defect)?;

    // When: SuccessfulProducerReport::decode validates the wire bytes.
    let observed = SuccessfulProducerReport::decode(&bytes);

    // Then: decoding returns the exact refusal class and reason for that defect.
    assert_eq!(observed.err(), Some(expected_error));
    Ok(())
}
