//! The initialization exception: a graph-only generation is authority only for the
//! authenticated initial training state (PROTOCOL-001 `parameter_generation_authority`). Each
//! test breaks one enumerated condition of that state, forging only what the condition needs.

use std::error::Error;

use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

use super::optimizer_update_cases::{applied_chain, assert_refused, differentiated_chain};
use super::process_fixture::string_member;
use super::training_chain::{StatePaths, TrainingChain};

const REFUSAL: &str = "a graph-only generation is authority only for the initial training state";
const RECORD: &str = "outputs/initialization_record.bin";

/// Returns `document` with the byte-count and SHA-256 binding of `old` moved to `new`.
fn rebind(document: &str, old: &[u8], new: &[u8]) -> String {
    let binding = |bytes: &[u8]| {
        format!(
            "\"byte_count\":\"{}\",\"sha256\":\"{}\"",
            bytes.len(),
            sha256_hex(bytes)
        )
    };
    document.replacen(&binding(old), &binding(new), 1)
}

/// Writes `record` as the lineage's record, re-roots the initial ledger in it and rebinds the
/// initial descriptor to that ledger; returns the initial state over the forged members.
fn relineage(chain: &TrainingChain, record: &str) -> Result<StatePaths, Box<dyn Error>> {
    let initial = StatePaths::initial();
    let original = chain.read(RECORD)?;
    let ledger = chain.read(&initial.neuron_reset_ledger)?;
    let rooted = String::from_utf8(ledger.clone())?.replacen(
        &sha256_hex(&original),
        &sha256_hex(record.as_bytes()),
        1,
    );
    let descriptor = String::from_utf8(chain.read(&initial.optimizer_state)?)?;
    chain
        .directory
        .write("forged_record.bin", record.as_bytes())?;
    chain
        .directory
        .write("forged_ledger.bin", rooted.as_bytes())?;
    chain.directory.write(
        "forged_optimizer_state.bin",
        rebind(&descriptor, &ledger, rooted.as_bytes()).as_bytes(),
    )?;
    Ok(StatePaths {
        optimizer_state: "forged_optimizer_state.bin".into(),
        neuron_reset_ledger: "forged_ledger.bin".into(),
        ..initial
    })
}

/// Returns `state` with the first element of its first first-moment record set to one.
fn moved_moment(state: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let budget = TensorPackResourceBudget::new(1 << 20, 64, 1 << 20);
    let mut records = decode_tensorpack(state, &sha256_hex(state), budget)?;
    let index = records
        .iter()
        .position(|record| record.name().as_str().ends_with(".first_moment"))
        .ok_or("first moment")?;
    let record = &records[index];
    let mut payload = record.payload().to_vec();
    payload[..4].copy_from_slice(&1.0_f32.to_le_bytes());
    let replacement = TensorRecord::new(
        TensorName::parse(record.name().as_str())?,
        record.data_type(),
        record.dimensions().to_vec(),
        payload,
    )?;
    records[index] = replacement;
    Ok(encode_tensorpack(records)?)
}

#[test]
fn should_refuse_a_graph_only_generation_when_the_state_is_not_the_initial_state()
-> Result<(), Box<dyn Error>> {
    // Given: one applied update, graph-only gradients of its next parameters (no parameter
    // state report), and its next descriptor relabelled with their graph-only generation.
    let chain = applied_chain("adamw32", &[])?;
    let backward = chain.backward(2, &StatePaths::after(1).parameters, None)?;
    assert_eq!(backward.status.code(), Some(0));
    let produced = chain.report("outputs/backward-2-report.json")?;
    let graph_only = string_member(&produced, "parameter_generation_id").ok_or("snapshot")?;
    let descriptor = String::from_utf8(chain.read(&StatePaths::after(1).optimizer_state)?)?;
    let minted = string_member(&descriptor, "parameter_generation_id").ok_or("descriptor")?;
    let forged = descriptor.replacen(&minted, &graph_only, 1);
    chain
        .directory
        .write("forged_optimizer_state.bin", forged.as_bytes())?;
    let state = StatePaths {
        optimizer_state: "forged_optimizer_state.bin".into(),
        ..StatePaths::after(1)
    };

    // When: apply 2 runs from that relabelled trained state.
    let output = chain.apply(2, &state, &[])?;

    // Then: a graph-only generation is refused as authority for a trained state.
    assert_refused(&chain, 2, &output, 2, REFUSAL)
}

#[test]
fn should_refuse_a_graph_only_generation_when_the_parameters_are_not_the_record_parameters()
-> Result<(), Box<dyn Error>> {
    // Given: graph-only gradients of the initial parameters and a lineage whose record names
    // other initial parameter bytes under the same initial generation.
    let chain = differentiated_chain()?;
    let parameters = chain.read(&StatePaths::initial().parameters)?;
    let record = chain.report(RECORD)?;
    let state = relineage(
        &chain,
        &record.replacen(&sha256_hex(&parameters), &"0".repeat(64), 1),
    )?;

    // When: apply 1 runs with that record.
    let extra = [("initialization_record", "forged_record.bin".to_owned())];
    let output = chain.apply_with(1, &state, &[], &extra)?;

    // Then: only the record's own initial parameters are initial training state.
    assert_refused(&chain, 1, &output, 2, REFUSAL)
}

#[test]
fn should_refuse_a_graph_only_generation_when_it_is_not_the_record_generation()
-> Result<(), Box<dyn Error>> {
    // Given: graph-only gradients of the initial parameters and a lineage whose record names
    // another initial generation for the same parameter bytes.
    let chain = differentiated_chain()?;
    let record = chain.report(RECORD)?;
    let generation = string_member(&record, "parameter_generation_id").ok_or("record")?;
    let state = relineage(&chain, &record.replacen(&generation, &"0".repeat(64), 1))?;

    // When: apply 1 runs with that record.
    let extra = [("initialization_record", "forged_record.bin".to_owned())];
    let output = chain.apply_with(1, &state, &[], &extra)?;

    // Then: the graph-only generation must also be the record's initial generation.
    assert_refused(&chain, 1, &output, 2, REFUSAL)
}

#[test]
fn should_refuse_a_graph_only_generation_when_the_payload_is_not_the_initial_state()
-> Result<(), Box<dyn Error>> {
    // Given: graph-only gradients of the initial parameters, and an optimizer payload with a
    // zero update count that is not the record's initial state (descriptor rebound to it).
    let chain = differentiated_chain()?;
    let initial = StatePaths::initial();
    let payload = chain.read(&initial.optimizer_state_tensorpack)?;
    let moved = moved_moment(&payload)?;
    let descriptor = String::from_utf8(chain.read(&initial.optimizer_state)?)?;
    chain.directory.write("moved_state.bin", &moved)?;
    chain.directory.write(
        "moved_optimizer_state.bin",
        rebind(&descriptor, &payload, &moved).as_bytes(),
    )?;
    let state = StatePaths {
        optimizer_state: "moved_optimizer_state.bin".into(),
        optimizer_state_tensorpack: "moved_state.bin".into(),
        ..initial
    };

    // When: apply 1 runs from that state.
    let output = chain.apply(1, &state, &[])?;

    // Then: only the record's own initial optimizer payload is initial training state.
    assert_refused(&chain, 1, &output, 2, REFUSAL)
}

#[test]
fn should_refuse_a_graph_only_generation_when_the_reset_ledger_is_not_empty()
-> Result<(), Box<dyn Error>> {
    // Given: graph-only gradients of the initial parameters, and the initial state whose ledger
    // (and the descriptor binding it) records one committed reset.
    let chain = differentiated_chain()?;
    let initial = StatePaths::initial();
    let ledger = chain.read(&initial.neuron_reset_ledger)?;
    let entry = r#"[{"block_number":"0","intermediate_index":"0","neuron_reset_generation":1}]"#;
    let reset = String::from_utf8(ledger.clone())?.replacen("[]", entry, 1);
    let descriptor = String::from_utf8(chain.read(&initial.optimizer_state)?)?;
    chain
        .directory
        .write("reset_ledger.bin", reset.as_bytes())?;
    chain.directory.write(
        "reset_optimizer_state.bin",
        rebind(&descriptor, &ledger, reset.as_bytes()).as_bytes(),
    )?;
    let state = StatePaths {
        optimizer_state: "reset_optimizer_state.bin".into(),
        neuron_reset_ledger: "reset_ledger.bin".into(),
        ..initial
    };

    // When: apply 1 runs from that state.
    let output = chain.apply(1, &state, &[])?;

    // Then: only an empty reset ledger is initial training state.
    assert_refused(&chain, 1, &output, 2, REFUSAL)
}
