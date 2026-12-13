//! A previously produced reset event bound to the current state it describes (PROTOCOL-001
//! `state_lineage_inputs`).

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::OptimizerVariant;

use super::CubeClResetMaterialProvider;
use super::when_training_state_is_composed_tests::training_state;
use crate::engine::test_support::next_generation;
use crate::optimizer::{
    OptimizerResetCoordinate, ResetLineage, bind_last_reset_event, decode_reset_event,
};

#[test]
fn should_bind_only_the_event_of_the_current_state_when_a_last_reset_event_is_supplied()
-> Result<(), Box<dyn Error>> {
    // Given: one completed reset of a training state, and decodable copies of its event that each
    // name another post-reset ledger, lineage, seed, variant, generation, cohort or coordinate.
    let mut state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let generation = state.engine().parameter_generation_id().as_str().to_owned();
    let candidate = state.prepare_optimizer_reset(
        &[OptimizerResetCoordinate::new(0, 1)],
        (&"a".repeat(64), None),
        &CubeClResetMaterialProvider::new(
            state.configuration(),
            state.initialization_record(),
            &generation,
        ),
        &next_generation("bound-reset")?,
    )?;
    state.adopt_optimizer_reset(candidate)?;
    let publication = state.last_reset_publication().ok_or("publication")?;
    let text = String::from_utf8(publication.event_payload().to_vec())?;
    let ledger = publication.generation_ledger_sha256().to_owned();
    let seed = state.initialization_record().parameter_seed();
    let cohort = decode_reset_event(text.as_bytes())?
        .selected_slices()
        .first()
        .ok_or("slice")?
        .selection()
        .update_cohort_ordinal();
    let copies = copies(
        &text,
        (
            &ledger,
            state
                .neuron_reset_ledger()
                .initialization_event_identity_sha256(),
        ),
        seed,
        cohort,
    );

    // When: the event and each copy are decoded and bound to the current state.
    let seed_identity = format!("0x{seed:016x}");
    let lineage = ResetLineage {
        configuration: state.configuration(),
        ledger: state.neuron_reset_ledger(),
        ledger_sha256: &ledger,
        parameter_seed_identity: &seed_identity,
    };
    let bound = |bytes: &[u8]| {
        decode_reset_event(bytes).is_ok_and(|event| bind_last_reset_event(&lineage, &event).is_ok())
    };
    let decoded = copies
        .iter()
        .map(|copy| decode_reset_event(copy.as_bytes()).is_ok())
        .collect::<Vec<_>>();
    let accepted = copies
        .iter()
        .map(|copy| bound(copy.as_bytes()))
        .collect::<Vec<_>>();

    // Then: the event binds; every copy decodes, and the binding refuses each.
    assert!(bound(text.as_bytes()));
    assert_eq!(decoded, [true; 7]);
    assert_eq!(accepted, [false; 7]);
    Ok(())
}

/// Decodable copies of `text` that each name another post-reset ledger, lineage, seed, variant,
/// generation, cohort or coordinate.
fn copies(text: &str, (ledger, lineage): (&str, &str), seed: u64, cohort: u64) -> [String; 7] {
    let cohort_member = |ordinal: u64| format!("\"update_cohort_ordinal\":\"{ordinal}\"");
    [
        text.replacen(ledger, &"b".repeat(64), 1),
        text.replacen(lineage, &"c".repeat(64), 1),
        text.replacen(
            &format!("\"0x{seed:016x}\""),
            &format!("\"0x{:016x}\"", seed ^ 1),
            1,
        ),
        text.replacen("\"adamw32\"", "\"hybrid_blockwise_adamw8bit\"", 1),
        text.replacen(
            "\"neuron_reset_generation\":1",
            "\"neuron_reset_generation\":2",
            1,
        ),
        text.replacen(&cohort_member(cohort), &cohort_member(cohort + 1), 1),
        text.replacen(
            "\"intermediate_index\":\"1\"",
            "\"intermediate_index\":\"2\"",
            1,
        ),
    ]
}
