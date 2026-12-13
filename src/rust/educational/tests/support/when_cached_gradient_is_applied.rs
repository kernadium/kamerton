//! Consumer-only cached-producer fixtures; these do not claim an rust_educational cached backward producer.

use crate::training_fixture::{new, output, run, run_verb};
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::cached_original(false)]
#[case::wrong_original_role(true)]
fn should_join_original_content_when_cached_producer_has_no_direct_input(
    #[case] wrong_role: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: real backward gradients and a synthetic cached-producer report retaining original lineage.
    let (_, mut consumer) =
        crate::apply_cases::fixture(crate::training_fixture::training_case::BINARY32_ADAMW, true)?;
    let report = String::from_utf8(consumer.inputs["gradient_snapshot_report"].clone())?;
    let mut report = cached_report(&report)?;
    if wrong_role {
        report = report.replace("\"name\":\"input\"", "\"name\":\"wrong\"");
    }
    consumer
        .inputs
        .insert("gradient_snapshot_report".into(), report.into_bytes());
    // When: apply consumes only state and gradient evidence, with no original input or cache bytes.
    let process = run_verb(&consumer, "apply-optimizer", false)?;
    // Then: valid original content reproduces the transaction; a wrong original role publishes no state.
    assert_eq!(
        process.status.code(),
        Some(if wrong_role { 2 } else { 0 }),
        "{}",
        consumer.report()?
    );
    if wrong_role {
        assert!(
            consumer
                .report()?
                .contains("cached gradient original input role differs")
        );
        assert_eq!(consumer.output_names()?, vec!["report.json"]);
    } else {
        let reference = new(false, false, false)?;
        assert_eq!(run(&reference, true)?.status.code(), Some(0));
        for role in [
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
        ] {
            assert_eq!(
                output(&consumer, role)?,
                output(&reference, role)?,
                "{role}"
            );
        }
    }
    Ok(())
}

fn cached_report(report: &str) -> Result<String, Box<dyn Error>> {
    let name = report.find("\"name\":\"input\"").ok_or("direct input")?;
    let start = report[..name].rfind('{').ok_or("input object")?;
    let end = name + report[name..].find('}').ok_or("input end")? + 1;
    let input = &report[start..end];
    let cache = input.replace("\"name\":\"input\"", "\"name\":\"activation_cache\"");
    let cache_report = input
        .replace("\"name\":\"input\"", "\"name\":\"activation_cache_report\"")
        .replace(
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID,
        )
        .replace(kamerton_tensorpack::MEDIA_TYPE, "application/json");
    let mut changed = report.to_owned();
    changed.replace_range(start..end, &format!("{cache},{cache_report}"));
    Ok(changed
        .replace("\"verb\":\"backward\"", "\"verb\":\"backward-from-cache\"")
        .replace(
            "\"producer_verb\":\"backward\"",
            "\"producer_verb\":\"backward-from-cache\"",
        ))
}
