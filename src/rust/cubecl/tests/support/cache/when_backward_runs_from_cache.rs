//! Black-box forward cache and `backward-from-cache`: the cached backward equals the complete
//! backward byte for byte, and a cache from another generation, batch, configuration or build is
//! refused before any numerical work.

use std::error::Error;
use std::process::Output;

use super::cache_chain::Overrides;
use super::optimizer_update_cases::{applied_chain, optimizer};
use super::process_fixture::{
    BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION, compiled_source, string_member,
};
use super::training_chain::{StatePaths, TrainingChain, pack};

/// A chain with forward 1's cache over the initial parameters.
fn cached_chain(execution: &str) -> Result<TrainingChain, Box<dyn Error>> {
    let chain = TrainingChain::initialized_in(&optimizer("adamw32"), execution)?;
    let forward = chain.forward_run(1, &StatePaths::initial().parameters, true)?;
    if forward.status.code() != Some(0) {
        return Err(chain.report("outputs/forward-1-report.json")?.into());
    }
    Ok(chain)
}

/// Asserts backward-from-cache `label` exited with `code`, reported `message` and published nothing.
fn assert_cached_refused(
    chain: &TrainingChain,
    label: usize,
    output: &Output,
    (code, message): (i32, &str),
) -> Result<(), Box<dyn Error>> {
    let report = chain.report(&format!("outputs/cached-{label}-report.json"))?;
    assert_eq!(output.status.code(), Some(code), "{report}");
    assert!(report.contains(message), "{report}");
    assert!(
        !chain
            .directory
            .exists(&format!("outputs/cached-{label}-gradient_snapshot.bin"))
    );
    Ok(())
}

#[test]
fn should_equal_the_complete_backward_when_backward_runs_from_the_forward_cache()
-> Result<(), Box<dyn Error>> {
    for execution in [REQUESTED_EXECUTION, BFLOAT16_REQUESTED_EXECUTION] {
        // Given: one forward with its cache and one complete backward, on the same parameters,
        // batch and target, and one forward without a cache.
        let chain = cached_chain(execution)?;
        let parameters = StatePaths::initial().parameters;
        let plain = chain.forward_run(2, &parameters, false)?;
        assert_eq!(plain.status.code(), Some(0));
        let complete = chain.backward(1, &parameters, None)?;
        assert_eq!(complete.status.code(), Some(0));

        // When: backward-from-cache consumes the cache.
        let output = chain.backward_from_cache((1, 1), &parameters, &[], Overrides::default())?;

        // Then: its outputs equal the complete backward's byte for byte; its snapshot names the
        // cache's source input, the target and the same generation; the forward outputs are the
        // same with or without the cache, whose snapshot has no target.
        let report = chain.report("outputs/cached-1-report.json")?;
        assert_eq!(output.status.code(), Some(0), "{report}");
        for (mine, theirs) in [
            (
                "outputs/cached-1-backward_output.bin",
                "outputs/backward-1-output.bin",
            ),
            (
                "outputs/cached-1-gradient_snapshot.bin",
                "outputs/backward-1-gradient_snapshot.bin",
            ),
            (
                "outputs/forward-1-output.bin",
                "outputs/forward-2-output.bin",
            ),
            ("outputs/forward-1-loss.bin", "outputs/forward-2-loss.bin"),
        ] {
            assert_eq!(chain.read(mine)?, chain.read(theirs)?, "{mine}");
        }
        let backward = chain.report("outputs/backward-1-report.json")?;
        assert!(
            report.contains("\"producer_verb\":\"backward-from-cache\""),
            "{report}"
        );
        for member in ["parameter_generation_id", "parameter_fingerprint_sha256"] {
            assert_eq!(
                string_member(&report, member),
                string_member(&backward, member)
            );
        }
        let identities = |text: &str| {
            let start = text.find("\"input_artifact_identities\":").unwrap_or(0);
            let end = text[start..]
                .find(",\"optimizer_state_identity\"")
                .map_or(0, |at| start + at);
            text[start..end].to_owned()
        };
        assert_eq!(identities(&report), identities(&backward));
        let forward = chain.report("outputs/forward-1-report.json")?;
        assert!(
            forward.contains("\"type\":\"activation_cache_v1\""),
            "{forward}"
        );
        assert!(
            forward.contains("\"target_artifact_identity\":null"),
            "{forward}"
        );
    }
    Ok(())
}

#[test]
fn should_refuse_a_cache_from_other_parameters() -> Result<(), Box<dyn Error>> {
    // Given: one applied update and a cache over the initial parameters.
    let chain = applied_chain("adamw32", &[])?;
    let forward = chain.forward_run(1, &StatePaths::initial().parameters, true)?;
    assert_eq!(forward.status.code(), Some(0));

    // When: backward-from-cache consumes that cache with the updated parameters.
    let parameters = StatePaths::after(1).parameters;
    let output = chain.backward_from_cache((1, 1), &parameters, &[], Overrides::default())?;

    // Then: the parameters are not the ones the cache was produced from.
    assert_cached_refused(&chain, 1, &output, (2, "cache producer parameters differ"))
}

#[test]
fn should_refuse_a_cache_with_another_batch_report() -> Result<(), Box<dyn Error>> {
    // Given: forward 1's cache, and forward 2 over another input batch with its own cache.
    let chain = cached_chain(REQUESTED_EXECUTION)?;
    chain
        .directory
        .write("input.bin", &pack("input", &[-0.25, 1.5])?)?;
    let other = chain.forward_run(2, &StatePaths::initial().parameters, true)?;
    assert_eq!(other.status.code(), Some(0));

    // When: backward-from-cache pairs forward 1's cache with forward 2's report.
    let report = (
        "activation_cache_report",
        "outputs/forward-2-report.json".to_owned(),
    );
    let parameters = StatePaths::initial().parameters;
    let output = chain.backward_from_cache((1, 1), &parameters, &[report], Overrides::default())?;

    // Then: the cache is not that report's payload.
    assert_cached_refused(
        &chain,
        1,
        &output,
        (2, "activation cache differs from its producer's payload"),
    )
}

#[test]
fn should_refuse_a_cache_under_another_configuration_or_build() -> Result<(), Box<dyn Error>> {
    // Given: forward 1's cache, a configuration with another learning rate, and another
    // authenticated producer source tree.
    let chain = cached_chain(REQUESTED_EXECUTION)?;
    let other = chain
        .training
        .replacen("0.009999999776482582", "0.019999999552965164", 1);
    assert_ne!(other, chain.training);
    let source = compiled_source()?;
    assert_ne!(source.tree(), "1111111111111111111111111111111111111111");
    let original_source = String::from_utf8(kamerton_contracts::v1::canonicalize_protocol_json(
        &source.record(),
    )?)?;
    let mut foreign_source = source.record();
    let kamerton_contracts::v1::ProtocolJsonValue::Object(fields) = &mut foreign_source else {
        return Err("compiled source is not an object".into());
    };
    fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "tree")
        .ok_or("compiled source tree absent")?
        .1 = kamerton_contracts::v1::ProtocolJsonValue::String("1".repeat(40).into());
    let foreign_source = String::from_utf8(kamerton_contracts::v1::canonicalize_protocol_json(
        &foreign_source,
    )?)?;
    let parameters = StatePaths::initial().parameters;

    // When: backward-from-cache runs under each.
    let configured = Overrides {
        configuration: Some(&other),
        source: None,
    };
    let first = chain.backward_from_cache((1, 1), &parameters, &[], configured)?;
    let foreign_report = forged(&chain, |text| {
        text.replacen(&original_source, &foreign_source, 1)
    })?;
    let second =
        chain.backward_from_cache((2, 1), &parameters, &[foreign_report], Overrides::default())?;

    // Then: each is refused for its binding.
    assert_cached_refused(
        &chain,
        1,
        &first,
        (
            2,
            "the complete configuration differs from the cache producer's",
        ),
    )?;
    assert_cached_refused(
        &chain,
        2,
        &second,
        (
            2,
            "the cache was produced by another implementation, build or route",
        ),
    )
}

#[test]
fn should_report_the_diagnostic_capture_unserved() -> Result<(), Box<dyn Error>> {
    // Given: forward 1's cache and a diagnostic capture selection naming some protocol artifact.
    let chain = cached_chain(REQUESTED_EXECUTION)?;
    let selection = [(
        "diagnostic_capture_selection",
        "outputs/forward-1-report.json".to_owned(),
    )];

    // When: backward-from-cache names the selection.
    let parameters = StatePaths::initial().parameters;
    let output =
        chain.backward_from_cache((1, 1), &parameters, &selection, Overrides::default())?;

    // Then: the role is reported unserved (exit 1, operation_not_implemented).
    assert_cached_refused(
        &chain,
        1,
        &output,
        (
            1,
            "the backward-from-cache diagnostic_capture_selection role is not served",
        ),
    )
}

/// One report edit.
type Edit = Box<dyn Fn(&str) -> String>;

/// Writes a copy of forward 1's report edited by `edit` and returns it as the report role.
fn forged(
    chain: &TrainingChain,
    edit: impl Fn(&str) -> String,
) -> Result<(&'static str, String), Box<dyn Error>> {
    let original = chain.report("outputs/forward-1-report.json")?;
    let copy = edit(&original);
    assert_ne!(copy, original);
    chain
        .directory
        .write("forged-report.json", copy.as_bytes())?;
    Ok(("activation_cache_report", "forged-report.json".to_owned()))
}

#[test]
fn should_refuse_a_cache_snapshot_that_misstates_its_binding() -> Result<(), Box<dyn Error>> {
    // Given: forward 1's cache and copies of its report whose snapshot names a target, another
    // source input or another record offset, or that claim another producer verb or another
    // execution identity.
    let chain = cached_chain(REQUESTED_EXECUTION)?;
    let input = string_member(&chain.report("outputs/forward-1-report.json")?, "sha256")
        .ok_or("input digest")?;
    let target = chain.identity("target", "target.bin")?;
    let edits = forgeries(input, target);
    let parameters = StatePaths::initial().parameters;

    for (label, (edit, code, message)) in edits.iter().enumerate() {
        // When: backward-from-cache consumes the cache with each copy.
        let report = forged(&chain, edit)?;
        let output = chain.backward_from_cache(
            (label + 1, 1),
            &parameters,
            &[report],
            Overrides::default(),
        )?;

        // Then: each misstatement is refused before any backward: a misstated payload as a
        // persisted-format error, another producer or execution as a usage error.
        assert_cached_refused(&chain, label + 1, &output, (*code, message))?;
    }
    Ok(())
}

/// Report edits, each with the exit code and message its refusal must carry: a named target,
/// another source input, another record offset, another producer verb, another execution.
fn forgeries(input: String, target: String) -> [(Edit, i32, &'static str); 5] {
    [
        (
            Box::new(move |text: &str| {
                text.replacen(
                    "\"target_artifact_identity\":null",
                    &format!("\"target_artifact_identity\":{target}"),
                    1,
                )
            }),
            4,
            "activation cache snapshot names a target, state or PRNG",
        ),
        (
            Box::new(move |text: &str| {
                let at = text.find("\"input_artifact_identities\"").unwrap_or(0);
                format!(
                    "{}{}",
                    &text[..at],
                    text[at..].replacen(&input, &"a".repeat(64), 1)
                )
            }),
            2,
            "cache source input differs from original forward",
        ),
        (
            Box::new(|text: &str| {
                text.replacen(
                    "\"payload_offset_bytes\":\"",
                    "\"payload_offset_bytes\":\"1",
                    1,
                )
            }),
            4,
            "the cache snapshot misstates its payload records",
        ),
        (
            Box::new(|text: &str| {
                text.replacen("\"verb\":\"forward\"", "\"verb\":\"backward\"", 1)
                    .replacen(
                        "\"producer_verb\":\"forward\"",
                        "\"producer_verb\":\"backward\"",
                        1,
                    )
            }),
            2,
            "activation cache report names no forward producer",
        ),
        (
            Box::new(|text: &str| {
                let at = text.find("\"execution_identities\"").unwrap_or(0);
                format!(
                    "{}{}",
                    &text[..at],
                    text[at..].replacen(
                        "\"device_id\":\"hip_device_0\"",
                        "\"device_id\":\"hip_device_1\"",
                        1
                    )
                )
            }),
            2,
            "the cache was produced under another execution identity",
        ),
    ]
}
