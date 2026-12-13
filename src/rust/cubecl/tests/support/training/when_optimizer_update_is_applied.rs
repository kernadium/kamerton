//! Black-box `apply-optimizer`: one producer-bound optimizer update in a fresh process, its
//! mutually bound next state, the update evidence, and its refusals.

use std::error::Error;
use std::process::Output;

use super::TRAINING_OPTIMIZER;
use super::process_fixture::{BFLOAT16_REQUESTED_EXECUTION, string_member};
use super::training_chain::{COHORT_COUNT, StatePaths, TrainingChain};

/// The two optimizer variants rust_cubecl serves.
pub(crate) const VARIANTS: [&str; 2] = ["adamw32", "hybrid_blockwise_adamw8bit"];

/// Returns the training optimizer section for one variant.
pub(crate) fn optimizer(variant: &str) -> String {
    TRAINING_OPTIMIZER.replace(
        "\"optimizer_variant\":\"adamw32\"",
        &format!("\"optimizer_variant\":\"{variant}\""),
    )
}

/// Returns the generation one side of the canonical update evidence binds.
pub(crate) fn side_generation(report: &str, side: &str) -> Option<String> {
    let start = report.find(&format!("\"{side}\":{{"))?;
    string_member(&report[start..], "parameter_generation_id")
}

/// Runs init, backward 1 and apply 1 with `frozen` cohorts in one fresh chain.
pub(crate) fn applied_chain(
    variant: &str,
    frozen: &[u64],
) -> Result<TrainingChain, Box<dyn Error>> {
    let chain = TrainingChain::initialized(&optimizer(variant))?;
    let backward = chain.backward(1, &StatePaths::initial().parameters, None)?;
    if backward.status.code() != Some(0) {
        return Err(chain.report("outputs/backward-1-report.json")?.into());
    }
    let output = chain.apply(1, &StatePaths::initial(), frozen)?;
    if output.status.code() != Some(0) {
        return Err(chain.report("outputs/apply-1-report.json")?.into());
    }
    Ok(chain)
}

#[test]
fn should_publish_one_bound_next_state_when_apply_optimizer_follows_backward()
-> Result<(), Box<dyn Error>> {
    for variant in VARIANTS {
        // Given: an initialized lineage and one backward producer report for its parameters.
        let chain = TrainingChain::initialized(&optimizer(variant))?;
        let backward = chain.backward(1, &StatePaths::initial().parameters, None)?;
        let produced = chain.report("outputs/backward-1-report.json")?;
        assert_eq!(backward.status.code(), Some(0), "{variant}: {produced}");

        // When: a fresh process applies one optimizer update from those gradients.
        let output = chain.apply(1, &StatePaths::initial(), &[])?;

        // Then: the four next-state artifacts commit and the update evidence binds both sides:
        // the initial generation and count before, the minted generation and count after.
        let report = chain.report("outputs/apply-1-report.json")?;
        assert_eq!(output.status.code(), Some(0), "{report}");
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
        let initial = StatePaths::initial();
        let record = chain.report("outputs/initialization_record.bin")?;
        let before = string_member(&record, "parameter_generation_id").ok_or("record")?;
        let descriptor = String::from_utf8(chain.read(&StatePaths::after(1).optimizer_state)?)?;
        let next = string_member(&descriptor, "parameter_generation_id").ok_or("descriptor")?;
        assert_ne!(before, next, "{variant}");
        let evidence = chain.update_evidence(1, &initial, [&before, &next], [0, 1])?;
        assert!(report.contains(&evidence), "{variant}: {report}");
        let source = String::from_utf8(chain.read(&initial.optimizer_state)?)?;
        let source = string_member(&source, "configuration_sha256").ok_or("source")?;
        assert!(report.contains(&format!(
            "\"source_state_configuration_sha256\":\"{source}\""
        )));
        assert_ne!(
            chain.read(&StatePaths::after(1).parameters)?,
            chain.read(&initial.parameters)?
        );
    }
    Ok(())
}

#[test]
fn should_publish_one_bound_next_state_when_the_chain_executes_in_bfloat16()
-> Result<(), Box<dyn Error>> {
    // Given: a bf16-storage lineage with its fp32 master and one bf16 backward producer report.
    let chain = TrainingChain::initialized_in(&optimizer("adamw32"), BFLOAT16_REQUESTED_EXECUTION)?;
    let backward = chain.backward(1, &StatePaths::initial().parameters, None)?;
    let produced = chain.report("outputs/backward-1-report.json")?;
    assert_eq!(backward.status.code(), Some(0), "{produced}");

    // When: a fresh bf16 process applies one optimizer update from those gradients.
    let output = chain.apply(1, &StatePaths::initial(), &[])?;

    // Then: the fp32 master parameters and moments advance once under the bf16 identity.
    let report = chain.report("outputs/apply-1-report.json")?;
    assert_eq!(output.status.code(), Some(0), "{report}");
    assert!(report.contains("\"compute_dtype\":\"bf16\""));
    assert!(report.contains("\"update_count\":\"1\""));
    assert_ne!(
        chain.read(&StatePaths::after(1).parameters)?,
        chain.read(&StatePaths::initial().parameters)?
    );
    Ok(())
}

#[test]
fn should_publish_identical_bytes_when_fresh_processes_apply_the_same_update()
-> Result<(), Box<dyn Error>> {
    // Given: two independent chains that initialize, differentiate and apply identically.
    let first = applied_chain("adamw32", &[])?;

    // When: the second chain runs the same three fresh processes.
    let second = applied_chain("adamw32", &[])?;

    // Then: every next-state artifact and the apply report are byte-identical.
    let after = StatePaths::after(1);
    for path in [
        after.parameters.as_str(),
        after.optimizer_state.as_str(),
        after.optimizer_state_tensorpack.as_str(),
        after.neuron_reset_ledger.as_str(),
        "outputs/apply-1-report.json",
    ] {
        assert_eq!(first.read(path)?, second.read(path)?, "{path}");
    }
    Ok(())
}

#[test]
fn should_keep_every_parameter_bit_while_advancing_the_generation_when_every_cohort_is_frozen()
-> Result<(), Box<dyn Error>> {
    // Given: a lineage with one backward producer report.
    let every_cohort = (0..COHORT_COUNT).collect::<Vec<_>>();

    // When: apply-optimizer freezes every update cohort.
    let chain = applied_chain("adamw32", &every_cohort)?;

    // Then: the parameter bytes are unchanged while the generation and update count advance.
    let report = chain.report("outputs/apply-1-report.json")?;
    assert_eq!(
        chain.read(&StatePaths::after(1).parameters)?,
        chain.read(&StatePaths::initial().parameters)?
    );
    assert_ne!(
        side_generation(&report, "before"),
        side_generation(&report, "after")
    );
    assert!(report.contains("\"update_count\":\"1\""));
    Ok(())
}

#[test]
fn should_refuse_before_numerical_work_when_the_gradients_bind_other_parameters()
-> Result<(), Box<dyn Error>> {
    // Given: one applied update and a second gradient snapshot of the initial parameters.
    let chain = applied_chain("adamw32", &[])?;
    let backward = chain.backward(2, &StatePaths::initial().parameters, None)?;
    assert_eq!(backward.status.code(), Some(0));

    // When: those gradients are applied to the advanced parameters and state.
    let output = chain.apply(2, &StatePaths::after(1), &[])?;

    // Then: the producer join refuses as a usage error and publishes no next state.
    let report = chain.report("outputs/apply-2-report.json")?;
    assert_eq!(output.status.code(), Some(2), "{report}");
    assert!(report.contains("parameters differ from those the gradients were produced from"));
    assert!(!chain.directory.exists(&StatePaths::after(2).parameters));
    Ok(())
}

/// Asserts apply `step` exited with `code`, reported `message`, and published no next state.
pub(crate) fn assert_refused(
    chain: &TrainingChain,
    step: usize,
    output: &Output,
    code: i32,
    message: &str,
) -> Result<(), Box<dyn Error>> {
    let report = chain.report(&format!("outputs/apply-{step}-report.json"))?;
    assert_eq!(output.status.code(), Some(code), "{report}");
    assert!(report.contains(message), "{report}");
    let after = StatePaths::after(step);
    for path in [
        &after.parameters,
        &after.optimizer_state,
        &after.optimizer_state_tensorpack,
        &after.neuron_reset_ledger,
    ] {
        assert!(!chain.directory.exists(path), "{path}");
    }
    Ok(())
}

/// Initializes an adamw32 chain and runs backward 1 on the initial parameters.
pub(crate) fn differentiated_chain() -> Result<TrainingChain, Box<dyn Error>> {
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let backward = chain.backward(1, &StatePaths::initial().parameters, None)?;
    if backward.status.code() != Some(0) {
        return Err(chain.report("outputs/backward-1-report.json")?.into());
    }
    Ok(chain)
}

#[test]
fn should_refuse_before_numerical_work_when_the_configuration_differs_from_the_producers()
-> Result<(), Box<dyn Error>> {
    // Given: gradients produced under the training configuration, and an otherwise identical
    // configuration with another learning rate.
    let mut chain = differentiated_chain()?;
    chain.training = chain.training.replace(
        "\"learning_rate\":0.009999999776482582",
        "\"learning_rate\":0.5",
    );

    // When: apply-optimizer runs those gradients under the changed configuration.
    let output = chain.apply(1, &StatePaths::initial(), &[])?;

    // Then: the producer join refuses as a usage error and publishes no next state.
    assert_refused(
        &chain,
        1,
        &output,
        2,
        "gradient snapshot configuration_sha256 differs",
    )
}

#[test]
fn should_refuse_before_numerical_work_when_the_snapshot_fingerprints_other_parameters()
-> Result<(), Box<dyn Error>> {
    // Given: a backward producer report whose snapshot record names another fingerprint.
    let chain = differentiated_chain()?;
    let path = "outputs/backward-1-report.json";
    let report = chain.report(path)?;
    let member = "\"parameter_fingerprint_sha256\":\"";
    let fingerprint =
        string_member(&report, "parameter_fingerprint_sha256").ok_or("fingerprint")?;
    let altered = report.replacen(
        &format!("{member}{fingerprint}"),
        &format!("{member}{}", "0".repeat(64)),
        1,
    );
    assert_ne!(altered, report);
    chain.directory.write(path, altered.as_bytes())?;

    // When: apply-optimizer consumes that report with the initial parameters.
    let output = chain.apply(1, &StatePaths::initial(), &[])?;

    // Then: the recomputed fingerprint refuses the join as a usage error.
    assert_refused(
        &chain,
        1,
        &output,
        2,
        "the gradient snapshot fingerprints other parameter content",
    )
}

#[test]
fn should_refuse_a_last_reset_event_when_apply_consumes_an_empty_ledger()
-> Result<(), Box<dyn Error>> {
    // Given: a backward producer report and an apply request on the initial state, whose ledger
    // is empty, that also names last_reset_event.
    let chain = differentiated_chain()?;
    let extra = [("last_reset_event", "outputs/init-report.json".to_owned())];

    // When: apply-optimizer runs the otherwise complete request.
    let output = chain.apply_with(1, &StatePaths::initial(), &[], &extra)?;

    // Then: the event is refused as a usage error and no next state is published.
    assert_refused(
        &chain,
        1,
        &output,
        2,
        "last_reset_event is supplied only while the ledger has entries",
    )
}

#[test]
fn should_rederive_every_declared_gradient_record_field_before_optimizer_execution()
-> Result<(), Box<dyn Error>> {
    for (from, to) in [
        ("\"records_sha256\":\"", "\"records_sha256\":\"0"),
        (
            "\"payload_offset_bytes\":\"",
            "\"payload_offset_bytes\":\"9",
        ),
        ("\"payload_byte_count\":\"", "\"payload_byte_count\":\"9"),
        ("\"shape_dimensions\":[\"", "\"shape_dimensions\":[\"9"),
        ("\"dtype_code\":1", "\"dtype_code\":4"),
        ("\"records\":[{", "\"records\":[{\"annotation\":null,"),
    ] {
        // Given: authenticated gradients and an authenticated report misstating one inventory field.
        let chain = differentiated_chain()?;
        let path = "outputs/backward-1-report.json";
        let report = chain.report(path)?;
        let altered = report.replacen(from, to, 1);
        assert_ne!(altered, report, "{from}");
        chain.directory.write(path, altered.as_bytes())?;

        // When: apply authenticates the changed report and independently decodes the snapshot.
        let output = chain.apply(1, &StatePaths::initial(), &[])?;

        // Then: forged inventory is persisted-format exit 4 and publishes no next-state member.
        assert_refused(&chain, 1, &output, 4, "misstates its payload records")?;
    }
    Ok(())
}

#[test]
fn should_refuse_an_authenticated_malformed_gradient_container_as_format_error()
-> Result<(), Box<dyn Error>> {
    // Given: a malformed snapshot whose changed bytes are faithfully authenticated by its report.
    let chain = differentiated_chain()?;
    let path = "outputs/backward-1-gradient_snapshot.bin";
    let bytes = chain.read(path)?;
    let mut malformed = bytes.clone();
    malformed[0] ^= 1;
    let report_path = "outputs/backward-1-report.json";
    let report = chain.report(report_path)?.replace(
        &kamerton_cryptography::sha256_hex(&bytes),
        &kamerton_cryptography::sha256_hex(&malformed),
    );
    chain.directory.write(path, &malformed)?;
    chain.directory.write(report_path, report.as_bytes())?;

    // When: apply admits the authenticated snapshot container.
    let output = chain.apply(1, &StatePaths::initial(), &[])?;

    // Then: malformed bytes are exit 4, never a post-admission numerical failure.
    assert_refused(&chain, 1, &output, 4, "invalid_apply_optimizer_artifact")
}

#[test]
fn should_distinguish_malformed_snapshot_members_from_well_formed_identity_contradictions()
-> Result<(), Box<dyn Error>> {
    // Given: one genuine backward report and mutations of its authenticated nested identities.
    let chain = differentiated_chain()?;
    let report_path = "outputs/backward-1-report.json";
    let report = chain.report(report_path)?;
    let cases = [
        (r#""phase":"backward""#, r#""phase":null"#, 4),
        (r#""phase":"backward""#, r#""phase":"forward""#, 2),
        (r#""type":"gradient_snapshot_v1""#, r#""type":3"#, 4),
        (
            r#""snapshot_identity":{"#,
            r#""snapshot_identity":{"annotation":null,"#,
            4,
        ),
        (r#""registered":true"#, r#""registered":"true""#, 4),
        (r#""registered":true"#, r#""registered":false"#, 2),
        (r#""family_id":"rust_cubecl""#, r#""family_id":6"#, 4),
        (
            r#""family_id":"rust_cubecl""#,
            r#""family_id":"rust_educational""#,
            2,
        ),
        ("nontext_producer_source_roots", "", 4),
        ("foreign_producer_source_roots", "", 2),
        (
            r#""execution_identities":{"requested_execution":{"accumulation_dtype":"fp32","#,
            r#""execution_identities":{"requested_execution":{"accumulation_dtype":"fp32","annotation":null,"#,
            4,
        ),
        (
            r#""snapshots":[{"#,
            r#""snapshots":[{"annotation":null,"#,
            4,
        ),
    ];
    for (index, (from, to, code)) in cases.into_iter().enumerate() {
        let altered = match from {
            "nontext_producer_source_roots" => mutate_report_roots(&report, true)?,
            "foreign_producer_source_roots" => mutate_report_roots(&report, false)?,
            _ => report.replacen(from, to, 1),
        };
        assert!(altered != report, "snapshot mutation had no effect: {from}");
        chain.directory.write(report_path, altered.as_bytes())?;
        let extra = [
            (
                "gradient_snapshot",
                "outputs/backward-1-gradient_snapshot.bin".to_owned(),
            ),
            ("gradient_snapshot_report", report_path.to_owned()),
        ];

        // When: a fresh consumer authenticates the mutated report against the unchanged payload.
        let step = index + 1;
        let output = chain.apply_with(step, &StatePaths::initial(), &[], &extra)?;

        // Then: representation and value refusals are distinct, atomic, and pre-admission.
        assert_refused(&chain, step, &output, code, "")?;
        let failed = chain.report(&format!("outputs/apply-{step}-report.json"))?;
        assert!(failed.contains(r#""source_state_configuration_sha256":null"#));
    }
    Ok(())
}

fn mutate_report_roots(report: &str, malformed: bool) -> Result<String, Box<dyn Error>> {
    use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
    let mut document = parse_json(report.as_bytes())?;
    let mut value = &mut document;
    for name in [
        "provenance",
        "snapshots",
        "0",
        "producer_identity",
        "source",
        "roots",
    ] {
        value = match value {
            ProtocolJsonValue::Object(fields) => fields
                .iter_mut()
                .find(|(key, _)| key.as_ref() == name)
                .map(|(_, value)| value)
                .ok_or("snapshot mutation member absent")?,
            ProtocolJsonValue::Array(entries) if name == "0" => entries
                .first_mut()
                .ok_or("snapshot mutation has no snapshot")?,
            _ => return Err("snapshot mutation path has the wrong representation".into()),
        };
    }
    *value = ProtocolJsonValue::Array(
        vec![if malformed {
            ProtocolJsonValue::Null
        } else {
            ProtocolJsonValue::String("src/rust/other/Cargo.toml".into())
        }]
        .into(),
    );
    Ok(String::from_utf8(canonicalize_protocol_json(&document)?)?)
}
