//! Cache authority across prediction-only, frozen-update and reset generations.
use super::cache_chain::Overrides;
use super::optimizer_update_cases::optimizer;
use super::process_fixture::{BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION, string_member};
use super::reset_chain::reset_paths;
use super::training_chain::{COHORT_COUNT, StatePaths, TrainingChain};
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
use std::{error::Error, process::Output};

fn success(chain: &TrainingChain, output: &Output, path: &str) -> Result<String, Box<dyn Error>> {
    let report = chain.report(path)?;
    assert_eq!(output.status.code(), Some(0), "{report}");
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    Ok(report)
}

#[test]
fn should_publish_prediction_and_cache_without_a_target_or_configured_loss()
-> Result<(), Box<dyn Error>> {
    for execution in [REQUESTED_EXECUTION, BFLOAT16_REQUESTED_EXECUTION] {
        // Given: initial parameters and a forward whose loss identity is explicitly null.
        let chain = TrainingChain::initialized_in(&optimizer("adamw32"), execution)?;
        let parameters = StatePaths::initial().parameters;

        // When: forward requests cache plus prediction, with neither target nor loss output.
        let output = chain.prediction_cache(&parameters)?;
        let report = success(&chain, &output, "outputs/prediction-report.json")?;

        // Then: both artifacts exist, no loss/target is fabricated, and the cache may be dumped.
        assert!(!chain.read("outputs/prediction-cache.bin")?.is_empty());
        assert!(!chain.read("outputs/prediction-output.bin")?.is_empty());
        assert!(!report.contains("\"name\":\"target\""));
        assert!(!report.contains("\"name\":\"loss\""));
        let dump = chain.dump_cache(
            1,
            "outputs/prediction-cache.bin",
            "outputs/prediction-report.json",
            false,
        )?;
        success(&chain, &dump, "outputs/dump-1-report.json")?;
        assert_eq!(
            chain.read("outputs/prediction-cache.bin")?,
            chain.read("outputs/dump-1-cache.bin")?
        );
    }
    Ok(())
}

#[rstest::rstest]
#[case::fp32_adamw(REQUESTED_EXECUTION, "adamw32")]
#[case::bf16_hybrid_q8(BFLOAT16_REQUESTED_EXECUTION, "hybrid_blockwise_adamw8bit")]
fn should_apply_cached_gradients_after_frozen_and_reset_generations(
    #[case] execution: &str,
    #[case] variant: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a fully frozen update changes generation while preserving parameter bytes.
    let chain = TrainingChain::initialized_in(&optimizer(variant), execution)?;
    let initial = StatePaths::initial();
    let first = chain.train_step(1, &initial, &(0..COHORT_COUNT).collect::<Vec<_>>(), &[])?;
    success(&chain, &first, "outputs/train-1-report.json")?;
    let trained = StatePaths::trained(1);
    assert_eq!(
        chain.read(&initial.parameters)?,
        chain.read(&trained.parameters)?
    );
    let authority = [(
        "parameter_state_report",
        "outputs/train-1-report.json".to_owned(),
    )];

    // When: cache production adopts that generation, then cached gradients drive an update.
    cache_update(&chain, 2, &trained, &authority)?;
    let reset = chain.reset(
        1,
        &StatePaths::after(2),
        &[(1, 2)],
        &[(
            "parameter_state_report",
            "outputs/apply-2-report.json".to_owned(),
        )],
    )?;
    success(&chain, &reset, &reset_paths(1).1)?;
    let reset_authority = [
        ("last_reset_event", reset_paths(1).0),
        ("parameter_state_report", reset_paths(1).1),
    ];
    cache_update(&chain, 3, &StatePaths::reset(1), &reset_authority)?;

    // Then: reset history survives the cached update and its generation is not its fingerprint.
    assert_eq!(
        chain.read(&StatePaths::reset(1).neuron_reset_ledger)?,
        chain.read(&StatePaths::after(3).neuron_reset_ledger)?
    );
    let report = chain.report("outputs/cached-3-report.json")?;
    assert_ne!(
        string_member(&report, "parameter_generation_id"),
        string_member(&report, "parameter_fingerprint_sha256")
    );
    Ok(())
}

pub(super) fn cache_update(
    chain: &TrainingChain,
    label: usize,
    state: &StatePaths,
    authority: &[(&str, String)],
) -> Result<(), Box<dyn Error>> {
    let forward = chain.forward_with(label, &state.parameters, true, authority)?;
    success(
        chain,
        &forward,
        &format!("outputs/forward-{label}-report.json"),
    )?;
    let cached =
        chain.backward_from_cache((label, label), &state.parameters, &[], Overrides::default())?;
    success(
        chain,
        &cached,
        &format!("outputs/cached-{label}-report.json"),
    )?;
    let complete = chain.backward_with(label, &state.parameters, authority)?;
    success(
        chain,
        &complete,
        &format!("outputs/backward-{label}-report.json"),
    )?;
    assert_eq!(
        chain.read(&format!("outputs/cached-{label}-gradient_snapshot.bin"))?,
        chain.read(&format!("outputs/backward-{label}-gradient_snapshot.bin"))?
    );
    assert_eq!(
        chain.read(&format!("outputs/cached-{label}-backward_output.bin"))?,
        chain.read(&format!("outputs/backward-{label}-output.bin"))?
    );
    // Apply consumes generation authority from its gradient producer, not parameter_state_report.
    let mut inputs = authority
        .iter()
        .filter(|(role, _)| *role == "last_reset_event")
        .cloned()
        .collect::<Vec<_>>();
    inputs.extend([
        (
            "gradient_snapshot",
            format!("outputs/cached-{label}-gradient_snapshot.bin"),
        ),
        (
            "gradient_snapshot_report",
            format!("outputs/cached-{label}-report.json"),
        ),
    ]);
    let applied = chain.apply_with(label, state, &[], &inputs)?;
    success(
        chain,
        &applied,
        &format!("outputs/apply-{label}-report.json"),
    )?;
    Ok(())
}

#[test]
fn should_require_exactly_one_cache_snapshot_in_both_consumers() -> Result<(), Box<dyn Error>> {
    // Given: an authentic forward cache and reports with zero or two copies of its snapshot.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let parameters = StatePaths::initial().parameters;
    success(
        &chain,
        &chain.forward_run(1, &parameters, true)?,
        "outputs/forward-1-report.json",
    )?;
    let original = chain.report("outputs/forward-1-report.json")?;
    for (label, count) in [(1, 0), (2, 2)] {
        let mut report = parse_json(original.as_bytes())?;
        let provenance = member_mut(&mut report, "provenance")?;
        let snapshots = member_mut(provenance, "snapshots")?;
        let ProtocolJsonValue::Array(records) = snapshots else {
            return Err("snapshot array absent".into());
        };
        let record = records.first().ok_or("snapshot absent")?.clone();
        *records = vec![record; count].into_boxed_slice();
        chain.directory.write(
            "altered-cache-report.json",
            &canonicalize_protocol_json(&report)?,
        )?;

        // When: both consumers authenticate the altered report itself.
        let extra = [(
            "activation_cache_report",
            "altered-cache-report.json".to_owned(),
        )];
        let backward =
            chain.backward_from_cache((label, 1), &parameters, &extra, Overrides::default())?;
        let dump = chain.dump_cache(
            label,
            "outputs/forward-1-activation_cache.bin",
            "altered-cache-report.json",
            false,
        )?;

        // Then: non-singleton snapshot authority is refused atomically by each route.
        assert_eq!(
            backward.status.code(),
            Some(2),
            "{}",
            chain.report(&format!("outputs/cached-{label}-report.json"))?
        );
        assert_eq!(
            dump.status.code(),
            Some(2),
            "{}",
            chain.report(&format!("outputs/dump-{label}-report.json"))?
        );
        assert!(
            !chain
                .directory
                .exists(&format!("outputs/cached-{label}-gradient_snapshot.bin"))
        );
        assert!(
            !chain
                .directory
                .exists(&format!("outputs/cached-{label}-backward_output.bin"))
        );
        assert!(
            !chain
                .directory
                .exists(&format!("outputs/dump-{label}-cache.bin"))
        );
    }
    Ok(())
}

fn member_mut<'a>(
    value: &'a mut ProtocolJsonValue,
    name: &str,
) -> Result<&'a mut ProtocolJsonValue, Box<dyn Error>> {
    let ProtocolJsonValue::Object(members) = value else {
        return Err("object absent".into());
    };
    members
        .iter_mut()
        .find(|(key, _)| key.as_ref() == name)
        .map(|(_, value)| value)
        .ok_or_else(|| "member absent".into())
}
