//! Ordinary inspect consumes actual process producers and publishes report last.
use super::process_fixture::{
    BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION, request_with_execution, string_member,
};
use super::training_chain::{PROTOCOL, SOURCE, StatePaths, TrainingChain, WORKLOAD, declare};
use kamerton_contracts::v1::{ProtocolJsonValue, parse_json};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};
use std::{error::Error, process::Output};

pub(super) fn inspect(
    chain: &TrainingChain,
    label: usize,
    configuration: &str,
    inputs: &[(&str, String)],
) -> Result<Output, Box<dyn Error>> {
    let path = format!("outputs/inspect-{label}.json");
    let output = declare("diagnostic_snapshot", PROTOCOL, &path);
    let request = request_with_execution(
        "inspect",
        configuration,
        (&chain.references(inputs)?, &output, "outputs"),
        &chain.execution,
    );
    Ok(chain.directory.run_in(
        "inspect",
        &request,
        &format!("outputs/inspect-{label}-report.json"),
        &SOURCE,
    )?)
}

pub(super) fn assert_result(
    chain: &TrainingChain,
    label: usize,
    output: Output,
    code: i32,
) -> Result<Option<ProtocolJsonValue>, Box<dyn Error>> {
    let report = chain.report(&format!("outputs/inspect-{label}-report.json"))?;
    assert_eq!(output.status.code(), Some(code), "{report}");
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    let path = format!("outputs/inspect-{label}.json");
    if code != 0 {
        assert!(!chain.directory.exists(&path));
        return Ok(None);
    }
    let bytes = chain.read(&path)?;
    assert!(report.contains(&sha256_hex(&bytes)));
    assert!(report.contains("\"selftest\":null"));
    Ok(Some(parse_json(&bytes)?))
}

pub(super) fn member(
    value: &ProtocolJsonValue,
    name: &str,
) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    kamerton_contracts::v1::snapshot_json::field(value, name)
        .ok_or_else(|| format!("missing {name}").into())
}

#[test]
fn should_join_exact_fresh_and_saved_generation_evidence_when_ordinary_inspect_runs()
-> Result<(), Box<dyn Error>> {
    // Given: fresh and later saved-state evidence under both existing stored dtype routes.
    // When: every process case joins bare parameters, optimizer pairs and authenticated snapshots.
    for execution in [REQUESTED_EXECUTION, BFLOAT16_REQUESTED_EXECUTION] {
        inspect_chain(execution)?;
    }
    // Then: the helper checks the independently authorized generation and relocated output bytes.
    Ok(())
}

fn inspect_chain(execution: &str) -> Result<(), Box<dyn Error>> {
    let (chain, after) = saved_chain(execution)?;
    let later = [
        ("parameters", after.parameters.clone()),
        ("optimizer_state", after.optimizer_state.clone()),
        (
            "optimizer_state_tensorpack",
            after.optimizer_state_tensorpack.clone(),
        ),
    ];
    inspect_saved(&chain, &after, &later)
}

fn saved_chain(execution: &str) -> Result<(TrainingChain, StatePaths), Box<dyn Error>> {
    // Given: an ordinary initialized lineage, with no caller-selected fixtures or fabricated ledger.
    let chain = TrainingChain::initialized_in(super::TRAINING_OPTIMIZER, execution)?;
    let initial = StatePaths::initial();
    let fresh = [
        ("parameters", initial.parameters.clone()),
        ("optimizer_state", initial.optimizer_state.clone()),
        (
            "optimizer_state_tensorpack",
            initial.optimizer_state_tensorpack.clone(),
        ),
    ];
    let init_configuration = chain.training.replace(
        &format!("\"workload_configuration\":{WORKLOAD}"),
        "\"workload_configuration\":null",
    );
    let observed = inspect(&chain, 0, &init_configuration, &fresh)?;
    assert_result(&chain, 0, observed, 0)?;
    assert_eq!(
        chain.backward(1, &initial.parameters, None)?.status.code(),
        Some(0)
    );
    assert_eq!(chain.apply(1, &initial, &[])?.status.code(), Some(0));
    let after = StatePaths::after(1);
    let report = "outputs/apply-1-report.json";
    assert_eq!(
        chain
            .forward_with(
                2,
                &after.parameters,
                true,
                &[("parameter_state_report", report.to_owned())]
            )?
            .status
            .code(),
        Some(0)
    );
    assert_eq!(
        chain
            .backward(2, &after.parameters, Some(report))?
            .status
            .code(),
        Some(0)
    );
    Ok((chain, after))
}

fn inspect_saved(
    chain: &TrainingChain,
    after: &StatePaths,
    later: &[(&str, String)],
) -> Result<(), Box<dyn Error>> {
    // When: bare parameters cannot authorize later optimizer state, but matching process snapshots can.
    assert_result(chain, 1, inspect(chain, 1, &chain.training, later)?, 2)?;
    let groups = [
        [
            ("activation_cache", "outputs/forward-2-activation_cache.bin"),
            ("activation_cache_report", "outputs/forward-2-report.json"),
        ],
        [
            (
                "gradient_snapshot",
                "outputs/backward-2-gradient_snapshot.bin",
            ),
            ("gradient_snapshot_report", "outputs/backward-2-report.json"),
        ],
    ];
    let mut complete = later.to_vec();
    for (index, group) in groups.iter().enumerate() {
        let mut selected = later.to_vec();
        selected.extend(group.iter().map(|(role, path)| (*role, (*path).to_owned())));
        assert_result(
            chain,
            index + 2,
            inspect(chain, index + 2, &chain.training, &selected)?,
            0,
        )?;
        complete.extend(group.iter().map(|(role, path)| (*role, (*path).to_owned())));
    }
    let full = assert_result(chain, 4, inspect(chain, 4, &chain.training, &complete)?, 0)?
        .ok_or("snapshot")?;
    let repeated = assert_result(chain, 5, inspect(chain, 5, &chain.training, &complete)?, 0)?
        .ok_or("snapshot")?;
    // Then: all evidence preserves the saved generation, with byte-stable output under relocation.
    assert_eq!(full, repeated);
    let descriptor = chain.report(&after.optimizer_state)?;
    assert_eq!(
        member(&full, "parameter_generation_id")?,
        ProtocolJsonValue::String(
            string_member(&descriptor, "parameter_generation_id")
                .ok_or("generation")?
                .into()
        )
    );
    assert!(
        matches!(member(&full, "evidence_artifact_identities")?, ProtocolJsonValue::Array(rows) if rows.len() == 7)
    );
    Ok(())
}

#[test]
fn should_publish_no_snapshot_when_inspect_evidence_is_partial_malformed_or_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: exact initialized parameters and neighboring one-rule invalid evidence requests.
    let chain = TrainingChain::initialized(super::TRAINING_OPTIMIZER)?;
    let initial = StatePaths::initial();
    let parameters = chain.read(&initial.parameters)?;
    chain
        .directory
        .write("malformed.bin", b"not a TensorPack")?;
    let mut records = decode_tensorpack(
        &parameters,
        &sha256_hex(&parameters),
        TensorPackResourceBudget::new(parameters.len() as u64, u32::MAX, parameters.len() as u64),
    )?;
    let original = &records[0];
    let mut payload = original.payload().to_vec();
    payload[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    records[0] = TensorRecord::new(
        TensorName::parse(original.name().as_str())?,
        original.data_type(),
        original.dimensions().to_vec(),
        payload,
    )?;
    chain
        .directory
        .write("nonfinite.bin", &encode_tensorpack(records)?)?;
    let controls = [
        (
            vec![
                ("parameters", initial.parameters.clone()),
                ("optimizer_state", initial.optimizer_state),
            ],
            2,
        ),
        (vec![("parameters", "malformed.bin".to_owned())], 4),
        (vec![("parameters", "nonfinite.bin".to_owned())], 3),
        (
            vec![
                ("parameters", initial.parameters),
                ("input", "input.bin".to_owned()),
            ],
            2,
        ),
    ];
    for (label, (inputs, code)) in controls.iter().enumerate() {
        // When: ordinary process admission and decoding reaches the specific invalid input.
        let output = inspect(&chain, label, &chain.training, inputs)?;
        // Then: the protocol failure is classified and report-last publication exposes no partial snapshot.
        assert_result(&chain, label, output, *code)?;
    }
    Ok(())
}
