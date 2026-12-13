//! No-report selection controls over authenticated metadata, not device-load evidence.

use super::require_initial;
use crate::process::when_ordinary_boundary_is_admitted_tests::base_request;
use kamerton_configuration::InitializationRecord;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, EngineRequestValues};
use std::error::Error;

#[rstest::rstest]
#[case::malformed(b"{")]
#[case::whitespace(b"{ }")]
#[case::newline(b"{}\n")]
fn should_classify_noncanonical_and_malformed_saved_record_bytes_as_format_errors(
    #[case] bytes: &[u8],
) {
    // Given: malformed and noncanonical saved record encodings.
    // When: require canonical representation before model/value admission.
    let observed = super::require_canonical_record(bytes)
        .err()
        .map(|error| error.0);
    // Then: encoding failures remain format errors.
    assert_eq!(observed, Some(4));
    assert_eq!(super::require_canonical_record(b"{}"), Ok(()));
}

const INITIAL: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const FOREIGN: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn fixture(foreign: &str) -> Result<(EngineRequest, InitializationRecord), Box<dyn Error>> {
    let base = base_request("null")?;
    let configuration = crate::process::initialization::configuration(&base)?;
    let record = crate::test_support::initialization_record(&configuration, INITIAL)?;
    let inputs = [
        ("parameters", record.parameter_tensorpack()),
        (
            "optimizer_state_tensorpack",
            record.initial_state_tensorpack().ok_or("state absent")?,
        ),
    ]
    .into_iter()
    .map(|(role, saved)| {
        ArtifactReference::new(
            role.into(),
            saved.contract_id().into(),
            saved.media_type().into(),
            format!("moved/{role}").into(),
            saved.byte_count().into(),
            if role == foreign {
                "f".repeat(64).into()
            } else {
                saved.sha256().into()
            },
        )
    })
    .collect::<Vec<_>>();
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "initial-selection".into(),
        verb: "train-step".into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: inputs.into(),
        expected_outputs: Box::new([]),
    });
    Ok((request, record))
}

#[rstest::rstest]
#[case::count_parameters(INITIAL, INITIAL, 1, true, "parameters")]
#[case::count_state(INITIAL, INITIAL, 1, true, "optimizer_state_tensorpack")]
#[case::ledger_parameters(INITIAL, INITIAL, 0, false, "parameters")]
#[case::ledger_state(INITIAL, INITIAL, 0, false, "optimizer_state_tensorpack")]
#[case::generation_parameters(FOREIGN, INITIAL, 0, true, "parameters")]
#[case::generation_state(FOREIGN, INITIAL, 0, true, "optimizer_state_tensorpack")]
#[case::fingerprint_parameters(INITIAL, FOREIGN, 0, true, "parameters")]
#[case::fingerprint_state(INITIAL, FOREIGN, 0, true, "optimizer_state_tensorpack")]
fn should_allow_only_exact_initial_content_without_a_report(
    #[case] generation: &str,
    #[case] fingerprint: &str,
    #[case] count: u64,
    #[case] empty: bool,
    #[case] role: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: unchanged initialized bytes moved to consumer paths and role names.
    let (request, record) = fixture("")?;
    assert_eq!(
        require_initial(&request, &record, (INITIAL, INITIAL), 0, true),
        Ok(())
    );
    // When: vary transaction authority while retaining the initial parameter fingerprint.
    let observed = require_initial(&request, &record, (generation, fingerprint), count, empty)
        .err()
        .map(|e| e.0);
    // Then: a later all-frozen update is not initial even if parameter bytes match.
    assert_eq!(observed, Some(2));
    let (request, record) = fixture(role)?;
    assert_eq!(
        require_initial(&request, &record, (INITIAL, INITIAL), 0, true)
            .err()
            .map(|e| e.0),
        Some(2)
    );
    Ok(())
}

#[rstest::rstest]
#[case::valid(br#"{"frozen_cohort_ordinals":["0","2"]}"#.as_slice(), None)]
#[case::malformed_json(b"{".as_slice(), Some(4))]
#[case::invalid_selection(br#"{"frozen_cohort_ordinals":["2","2"]}"#.as_slice(), Some(2))]
#[case::out_of_range(br#"{"frozen_cohort_ordinals":["999"]}"#.as_slice(), Some(2))]
fn should_classify_freeze_selection_encoding_vs_semantic_refusals(
    #[case] payload: &[u8],
    #[case] expected_error: Option<u8>,
) -> Result<(), Box<dyn Error>> {
    use crate::process::when_ordinary_boundary_is_admitted_tests::Fixture;
    use kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID;
    use kamerton_cryptography::sha256_hex;
    use kamerton_runner_support::authenticate_inputs;
    // Given: a real model configuration and an authenticated freeze_selection artifact.
    let fixture = Fixture::new()?;
    let base = base_request("null")?;
    let configuration = crate::process::initialization::configuration(&base)?;
    std::fs::write(fixture.0.join("freeze.json"), payload)?;
    let freeze_ref = ArtifactReference::new(
        "freeze_selection".into(),
        ENGINE_PROTOCOL_CONTRACT_ID.into(),
        "application/json".into(),
        "freeze.json".into(),
        payload.len().to_string().into(),
        sha256_hex(payload).into(),
    );
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "freeze-check".into(),
        verb: "train-step".into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: vec![freeze_ref].into(),
        expected_outputs: Box::new([]),
    });
    let authenticated = authenticate_inputs(
        &fixture.0.join("request.json"),
        &request,
        &["freeze_selection"],
    )
    .map_err(|error| format!("{error:?}"))?;
    // When: training_state::freeze decodes and binds the cohort selection.
    let observed = super::freeze(&request, &authenticated, &configuration);
    // Then: valid selections succeed while encoding and semantic violations separate into 4 vs 2.
    assert_eq!(observed.err().map(|e| e.0), expected_error);
    Ok(())
}

#[test]
fn should_refuse_missing_authenticated_bytes_and_mismatched_reset_event_pairing()
-> Result<(), Box<dyn Error>> {
    use kamerton_contracts::v1::{
        NeuronResetGenerationEntry, NeuronResetGenerationLedger,
        encode_neuron_reset_generation_ledger,
    };
    // Given: an authenticated initialization_record and empty vs non-empty reset ledgers.
    let base = base_request("null")?;
    let configuration = crate::process::initialization::configuration(&base)?;
    let record = crate::test_support::initialization_record(&configuration, INITIAL)?;
    let record_bytes = record.serialize()?;
    let root = record.sha256()?;
    let empty = NeuronResetGenerationLedger::new(&root, vec![])?;
    let nonempty =
        NeuronResetGenerationLedger::new(&root, vec![NeuronResetGenerationEntry::new(0, 1, 1)?])?;
    let empty_bytes = encode_neuron_reset_generation_ledger(&empty)?;
    let nonempty_bytes = encode_neuron_reset_generation_ledger(&nonempty)?;
    // When: admit_lineage validates empty/non-empty ledgers paired or unpaired with last_reset_event.
    let results = [
        check_lineage_case(&base, &configuration, &record_bytes, &empty_bytes, None)?,
        check_lineage_case(
            &base,
            &configuration,
            &record_bytes,
            &empty_bytes,
            Some(b"{}"),
        )?,
        check_lineage_case(&base, &configuration, &record_bytes, &nonempty_bytes, None)?,
        check_lineage_case(
            &base,
            &configuration,
            &record_bytes,
            &nonempty_bytes,
            Some(b"{"),
        )?,
        check_lineage_case(&base, &configuration, &record_bytes, b"{", None)?,
    ];
    // Then: empty without event succeeds; mismatched presence uses exit 2; malformed JSON uses exit 4.
    assert_eq!(results, [None, Some(2), Some(2), Some(4), Some(4)]);
    Ok(())
}

fn check_lineage_case(
    base: &EngineRequest,
    configuration: &kamerton_configuration::AdmittedConfiguration,
    record_bytes: &[u8],
    ledger_bytes: &[u8],
    event_bytes: Option<&[u8]>,
) -> Result<Option<u8>, Box<dyn Error>> {
    use crate::process::when_ordinary_boundary_is_admitted_tests::Fixture;
    use kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID;
    use kamerton_cryptography::sha256_hex;
    use kamerton_runner_support::authenticate_inputs;
    let fixture = Fixture::new()?;
    std::fs::write(fixture.0.join("init_rec.json"), record_bytes)?;
    std::fs::write(fixture.0.join("ledger.json"), ledger_bytes)?;
    let mut inputs = vec![
        ArtifactReference::new(
            "initialization_record".into(),
            kamerton_configuration::INITIALIZATION_CONTRACT_ID.into(),
            "application/json".into(),
            "init_rec.json".into(),
            record_bytes.len().to_string().into(),
            sha256_hex(record_bytes).into(),
        ),
        ArtifactReference::new(
            "neuron_reset_ledger".into(),
            "kamerton:optimizer_state:1.0".into(),
            "application/json".into(),
            "ledger.json".into(),
            ledger_bytes.len().to_string().into(),
            sha256_hex(ledger_bytes).into(),
        ),
    ];
    let mut roles = vec!["initialization_record", "neuron_reset_ledger"];
    if let Some(event) = event_bytes {
        std::fs::write(fixture.0.join("event.json"), event)?;
        inputs.push(ArtifactReference::new(
            "last_reset_event".into(),
            ENGINE_PROTOCOL_CONTRACT_ID.into(),
            "application/json".into(),
            "event.json".into(),
            event.len().to_string().into(),
            sha256_hex(event).into(),
        ));
        roles.push("last_reset_event");
    }
    let req = EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "lineage-check".into(),
        verb: "train-step".into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: inputs.into(),
        expected_outputs: Box::new([]),
    });
    let auth = authenticate_inputs(&fixture.0.join("request.json"), &req, &roles)
        .map_err(|error| format!("{error:?}"))?;
    assert_eq!(
        super::input_bytes(&auth, "absent_role").err().map(|e| e.0),
        Some(4)
    );
    Ok(super::admit_lineage(&req, &auth, configuration)
        .err()
        .map(|e| e.0))
}
