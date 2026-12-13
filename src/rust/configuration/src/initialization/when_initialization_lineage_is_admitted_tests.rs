//! Model-only identity, explicit workload, and ordinary seed/record authentication.

use super::{
    AdmittedConfiguration, AuthenticatedInitializationInput, InitializationRecord,
    ModelConfiguration, ModelConfigurationValues, WorkloadConfiguration, configuration_sha256,
    model_identity_bytes, model_sha256,
};
use crate::test_support::{GRAPH_ONLY, initialization_input};
use kamerton_contracts::v1::ArtifactReference;
use rstest::rstest;
use std::error::Error;

#[test]
fn should_roundtrip_current_maps_when_ordinary_initialization_is_admitted()
-> Result<(), Box<dyn Error>> {
    // Given: current graph-only and training records, independent of immutable old KAT bytes.
    let model = model()?;
    for training in [false, true] {
        let record = record(&model, training)?;
        let bytes = record.serialize()?;
        // When: exact current semantic-map bytes are independently authenticated and decoded.
        let admitted = InitializationRecord::admit(
            &bytes,
            bytes.len() as u64,
            &configuration_sha256(&bytes),
            &model,
        )?;
        // Then: seed, model lineage, artifact references and the current shape survive unchanged.
        assert_eq!(admitted, record);
        assert_eq!(admitted.parameter_seed(), 0x0123_4567_89ab_cdef);
        assert_eq!(admitted.initial_state_tensorpack().is_some(), training);
        let parsed = kamerton_contracts::v1::parse_json(&bytes)?;
        assert_eq!(parsed.object_members().ok_or("record")?.len(), 10);
    }
    Ok(())
}

#[test]
fn should_refuse_unknown_shape_and_meaning_mutations_when_initialization_is_reauthenticated()
-> Result<(), Box<dyn Error>> {
    // Given: genuine current lineage plus separate unknown-shape and meaning mutations with fresh hashes.
    let model = model()?;
    let bytes = record(&model, true)?.serialize()?;
    let mutations = crate::test_support::semantic_record_mutations(
        &bytes,
        kamerton_contracts::v1::consumed_versions::RecordMeaning::Initialization,
    )?;
    assert_eq!(mutations.len(), 11);
    // When: current admission reaches the semantic fields after successful artifact authentication.
    for (name, changed) in mutations {
        let refusal = InitializationRecord::admit(
            &changed,
            changed.len() as u64,
            &configuration_sha256(&changed),
            &model,
        )
        .err();
        // Then: no missing, unknown, changed, unused extra, or missing-map shape is admitted.
        assert!(
            matches!(refusal, Some(super::ConfigurationError::Syntax(_))),
            "{name}: {refusal:?}"
        );
    }
    Ok(())
}

#[test]
fn should_match_canonical_model_identity_when_only_architecture_is_projected()
-> Result<(), Box<dyn Error>> {
    // Given: the independent canonical/.NET model identity known answer.
    let model = model()?;
    // When: the model-only projection is encoded and hashed.
    let bytes = model_identity_bytes(&model)?;
    // Then: its exact extent and identity match, without workload or initialization fields.
    assert_eq!(bytes.len(), 228);
    assert_eq!(
        model_sha256(&model)?,
        "44822d4be0f9aee7210ad2e7f862bc848ba11d4dda37a2d0eab8256a2b403c1b"
    );
    assert!(!String::from_utf8(bytes)?.contains("parameter_seed"));
    Ok(())
}

#[rstest]
#[case::graph_only(
    false,
    998,
    "493e0b886e204068490ad8a77ea8ec3b99a8644b9e1067a89f9a580490b87df0"
)]
#[case::training(
    true,
    1271,
    "5ec4da453ad2c6c54939d1c0e11d5830902367d3dbedc9061f5eb3bef02dc78a"
)]
fn should_match_canonical_record_when_ordinary_lineage_is_encoded(
    #[case] training: bool,
    #[case] byte_count: usize,
    #[case] expected: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: unchanged authored model/seed/artifact facts; current metadata was reconstructed
    // independently only after reproducing both original exact counts and SHA-256 identities.
    let model = model()?;
    let record = record(&model, training)?;
    // When: the ordinary record is serialized and independently re-admitted.
    let bytes = record.serialize()?;
    let admitted = InitializationRecord::admit(&bytes, bytes.len() as u64, expected, &model)?;
    // Then: the approved current metadata identity, seed and graph/training distinction match.
    assert_eq!(bytes.len(), byte_count);
    assert_eq!(record.sha256()?, expected);
    assert_eq!(admitted, record);
    assert_eq!(record.parameter_seed(), 0x0123_4567_89ab_cdef);
    assert_eq!(record.initial_state_tensorpack().is_some(), training);
    Ok(())
}

#[rstest]
#[case::missing(br#"{}"#)]
#[case::number(br#"{"parameter_seed":291}"#)]
#[case::uppercase(br#"{"parameter_seed":"0x0123456789ABCDEF"}"#)]
#[case::short(br#"{"parameter_seed":"0x123"}"#)]
#[case::extra(br#"{"extra":null,"parameter_seed":"0x0123456789abcdef"}"#)]
#[case::duplicate(
    br#"{"parameter_seed":"0x0123456789abcdef","parameter_seed":"0x0123456789abcdef"}"#
)]
#[case::newline(b"{\"parameter_seed\":\"0x0123456789abcdef\"}\n")]
fn should_refuse_seed_input_when_authenticated_bytes_are_not_current(#[case] bytes: &[u8]) {
    // Given: authenticated bytes with one closed-input violation.
    let digest = configuration_sha256(bytes);
    // When: seed admission checks the exact current shape, not a configuration default.
    let observed = AuthenticatedInitializationInput::admit(bytes, bytes.len() as u64, &digest);
    // Then: no usable seed escapes.
    assert!(observed.is_err());
}

#[rstest]
#[case::unknown_field("\"model_sha256\":", "\"extra\":null,\"model_sha256\":")]
#[case::semantic_law(
    "\"initialization\":\"h_fanin_d1_v1\"",
    "\"initialization\":\"other_v1\""
)]
#[case::algorithm("h_fanin_d1_v1", "other")]
#[case::seed("0x0123456789abcdef", "0x0123456789ABCDEF")]
#[case::absolute_path(
    "objects/initial-parameters.tensorpack",
    "/objects/initial-parameters.tensorpack"
)]
#[case::parent_path(
    "objects/initial-parameters.tensorpack",
    "objects/../initial-parameters.tensorpack"
)]
#[case::empty_path("objects/initial-parameters.tensorpack", "")]
#[case::zero_count("\"byte_count\":\"257\"", "\"byte_count\":\"0\"")]
#[case::leading_zero("\"byte_count\":\"257\"", "\"byte_count\":\"0257\"")]
#[case::overflow_count("\"byte_count\":\"257\"", "\"byte_count\":\"18446744073709551616\"")]
#[case::role("\"name\":\"initial_parameters\"", "\"name\":\"parameters\"")]
#[case::contract("kamerton:initialization:1.0", "kamerton:initialization:2.0")]
fn should_refuse_record_when_corrupt_fields_are_reauthenticated(
    #[case] before: &str,
    #[case] after: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a current ordinary record with exactly one changed field and fresh outer identity.
    let model = model()?;
    let bytes = String::from_utf8(record(&model, true)?.serialize()?)?;
    assert!(bytes.contains(before));
    let changed = bytes.replacen(before, after, 1).into_bytes();
    // When: field validation follows successful outer authentication.
    let observed = InitializationRecord::admit(
        &changed,
        changed.len() as u64,
        &configuration_sha256(&changed),
        &model,
    );
    // Then: rehashing a malformed record never makes its contents valid.
    assert!(observed.is_err());
    Ok(())
}

#[test]
fn should_refuse_unrelated_lineage_when_model_or_root_differs() -> Result<(), Box<dyn Error>> {
    // Given: a source training record and a model with one different architecture value.
    let source = model()?;
    let record = record(&source, true)?;
    let bytes = record.serialize()?;
    let other = crate::test_support::model_configuration(8, 8, 11, 2, 8, false)?;
    // When: stored admission checks the model and lineage checks the ledger root.
    let model_mismatch =
        InitializationRecord::admit(&bytes, bytes.len() as u64, &record.sha256()?, &other);
    let root_mismatch = record.require_training_lineage(&source, &"0".repeat(64));
    // Then: both refuse independently; the correct source model/root still succeeds.
    assert!(model_mismatch.is_err());
    assert!(root_mismatch.is_err());
    record.require_training_lineage(&source, &record.sha256()?)?;
    Ok(())
}

#[rstest]
#[case::absent("null", None)]
#[case::prediction("{\"batch_size\":3,\"loss_identity\":null}", Some(3))]
#[case::loss("{\"batch_size\":7,\"loss_identity\":\"mean_squared_error\"}", Some(7))]
fn should_keep_model_identity_when_workload_changes(
    #[case] workload: &str,
    #[case] batch: Option<i32>,
) -> Result<(), Box<dyn Error>> {
    // Given: the same model paired with one explicit optional workload.
    let original = AdmittedConfiguration::admit(
        GRAPH_ONLY,
        GRAPH_ONLY.len() as u64,
        &configuration_sha256(GRAPH_ONLY),
    )?;
    let bytes = String::from_utf8_lossy(GRAPH_ONLY)
        .replace(
            "{\"batch_size\":4,\"loss_identity\":\"mean_squared_error\"}",
            workload,
        )
        .into_bytes();
    // When: current configuration admission includes its distinct workload identity.
    let admitted =
        AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &configuration_sha256(&bytes))?;
    // Then: model identity remains equal while workload is explicitly present or absent.
    assert_eq!(
        model_sha256(original.model_configuration())?,
        model_sha256(admitted.model_configuration())?
    );
    assert_eq!(
        admitted
            .workload_configuration()
            .map(WorkloadConfiguration::batch_size),
        batch
    );
    assert_ne!(
        original.configuration_sha256(),
        admitted.configuration_sha256()
    );
    Ok(())
}

#[rstest]
#[case::batch("\"block_count\":2", "\"batch_size\":4,\"block_count\":2")]
#[case::loss(
    "\"model_width\":64",
    "\"loss_identity\":\"mean_squared_error\",\"model_width\":64"
)]
#[case::seed(
    "\"rms_epsilon\":",
    "\"parameter_seed\":\"0x0000000000000123\",\"rms_epsilon\":"
)]
fn should_refuse_unexpected_model_fields_when_current_contract_is_named(
    #[case] before: &str,
    #[case] after: &str,
) {
    // Given: current-contract bytes containing an unexpected model field.
    let bytes = String::from_utf8_lossy(GRAPH_ONLY)
        .replace(before, after)
        .into_bytes();
    // When: exact current schema admission runs.
    let observed =
        AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &configuration_sha256(&bytes));
    // Then: no fallback reader or compatibility alias accepts the unexpected field.
    assert!(observed.is_err());
}

fn model() -> Result<ModelConfiguration, super::ConfigurationError> {
    ModelConfiguration::new(ModelConfigurationValues {
        input_width: 8,
        model_width: 8,
        intermediate_width: 11,
        block_count: 2,
        output_width: 7,
        output_bias: false,
        rms_epsilon: 2.0_f64.powi(-20),
    })
}

fn record(
    model: &ModelConfiguration,
    training: bool,
) -> Result<InitializationRecord, super::ConfigurationError> {
    let reference = |name: &str, path: &str, count: &str, digest: &str| {
        ArtifactReference::new(
            name.into(),
            "kamerton:tensorpack:1.0".into(),
            "application/vnd.kamerton.tensorpack.v1".into(),
            path.into(),
            count.into(),
            digest.into(),
        )
    };
    let parameters = reference(
        "initial_parameters",
        "objects/initial-parameters.tensorpack",
        "257",
        &"a".repeat(64),
    );
    let state = training.then(|| {
        reference(
            "initial_optimizer_state_tensorpack",
            "objects/initial-state.tensorpack",
            "1024",
            &"b".repeat(64),
        )
    });
    InitializationRecord::create(
        model,
        &initialization_input(0x0123_4567_89ab_cdef)?,
        parameters,
        &"c".repeat(64),
        state,
    )
}
