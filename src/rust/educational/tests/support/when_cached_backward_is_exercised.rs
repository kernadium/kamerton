//! Actual ordinary process cache producers, consumers and immutable dump/replay chains.

use crate::fixture::Fixture;
use crate::training_fixture::{output, run_verb};
use kamerton_educational::configuration::LossIdentity;
use rstest::rstest;
use std::error::Error;

fn configuration_copy(source: &Fixture) -> Result<Fixture, Box<dyn Error>> {
    let mut fixture = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    fixture.configuration = source.configuration.clone();
    fixture.requested_execution = source.requested_execution.clone();
    fixture.inputs = source.inputs.clone();
    fixture.outputs = source.outputs.clone();
    Ok(fixture)
}

pub(crate) fn cached_consumer(producer: &Fixture) -> Result<Fixture, Box<dyn Error>> {
    let mut fixture = configuration_copy(producer)?;
    fixture
        .inputs
        .retain(|role, _| ["parameters", "target"].contains(&role.as_str()));
    fixture.inputs.insert(
        "activation_cache".into(),
        output(producer, "activation_cache")?,
    );
    fixture.inputs.insert(
        "activation_cache_report".into(),
        producer.report()?.into_bytes(),
    );
    fixture.outputs = ["gradient_snapshot", "backward_output"]
        .map(str::to_owned)
        .to_vec();
    Ok(fixture)
}

pub(crate) fn produce(fixture: &mut Fixture) -> Result<(), Box<dyn Error>> {
    fixture.outputs = ["loss", "activation_cache", "output"]
        .map(str::to_owned)
        .to_vec();
    assert_eq!(
        run_verb(fixture, "forward", true)?.status.code(),
        Some(0),
        "{}",
        fixture.report()?
    );
    Ok(())
}

fn compare_backward(producer: &Fixture) -> Result<Fixture, Box<dyn Error>> {
    let consumer = cached_consumer(producer)?;
    let mut ordinary = configuration_copy(producer)?;
    ordinary.outputs = consumer.outputs.clone();
    assert_eq!(
        run_verb(&ordinary, "backward", true)?.status.code(),
        Some(0),
        "{}",
        ordinary.report()?
    );
    assert_eq!(
        run_verb(&consumer, "backward-from-cache", true)?
            .status
            .code(),
        Some(0),
        "{}",
        consumer.report()?
    );
    for role in ["backward_output", "gradient_snapshot"] {
        assert_eq!(output(&consumer, role)?, output(&ordinary, role)?);
    }
    assert!(!consumer.inputs.contains_key("input"));
    Ok(consumer)
}

#[rstest]
#[case::fp32_mse(false, false)]
#[case::bf16_mse(true, false)]
#[case::fp32_ce(false, true)]
#[case::bf16_ce(true, true)]
fn should_match_ordinary_backward_when_only_saved_cache_is_supplied(
    #[case] bf16: bool,
    #[case] ce: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: A real forward cache and separately authenticated target/parameters.
    let loss = if ce {
        LossIdentity::SoftmaxCrossEntropy
    } else {
        LossIdentity::MeanSquaredError
    };
    let mut producer = Fixture::new(bf16, Some(loss))?;
    produce(&mut producer)?;
    // When: Cached and ordinary backward run in independent actual processes.
    let consumer = compare_backward(&producer)?;
    // Then: Exact outputs agree and the gradient snapshot binds the original input content.
    assert!(
        consumer
            .report()?
            .contains("\"producer_verb\":\"backward-from-cache\"")
    );
    assert!(
        consumer
            .report()?
            .contains("\"input_artifact_identities\":[{\"byte_count\":")
    );
    Ok(())
}

#[rstest]
#[case::update(false, false)]
#[case::frozen(true, false)]
#[case::reset(false, true)]
fn should_preserve_later_generation_across_forward_cache_and_cached_backward(
    #[values(false, true)] bfloat16: bool,
    #[case] frozen: bool,
    #[case] reset: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: Actual later/update, unchanged all-frozen, or post-reset state authority.
    let (state, mut producer) = crate::parameter_state_cases::fixture(bfloat16, frozen, reset)?;
    let descriptor = String::from_utf8(output(&state, "next_optimizer_state")?)?;
    let generation = crate::reset_fixture::text_field(&descriptor, "parameter_generation_id")?;
    produce(&mut producer)?;
    // When: The cached consumer adopts generation solely from the authenticated cache report.
    let consumer = compare_backward(&producer)?;
    // Then: Numerical bytes and the opaque later generation agree with ordinary backward.
    assert!(
        consumer
            .report()?
            .contains(&format!("\"parameter_generation_id\":\"{generation}\""))
    );
    assert!(!consumer.inputs.contains_key("parameter_state_report"));
    assert!(!consumer.inputs.contains_key("last_reset_event"));
    Ok(())
}

#[rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_republish_identical_cache_and_replay_fresh_backward_authority(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: One real immutable cache, not a recomputable input substitute.
    let mut producer = Fixture::new(bf16, Some(LossIdentity::MeanSquaredError))?;
    produce(&mut producer)?;
    let direct = compare_backward(&producer)?;
    let mut dump = cached_consumer(&producer)?;
    crate::cache_republication_cases::configure_dump(&mut dump)?;
    // When: Dump republishes it and two later processes independently consume the same bytes.
    assert_eq!(
        run_verb(&dump, "dump-activations", true)?.status.code(),
        Some(0),
        "{}",
        dump.report()?
    );
    assert_eq!(
        output(&dump, "activation_cache")?,
        output(&producer, "activation_cache")?
    );
    for _ in 0..2 {
        let mut replay = cached_consumer(&producer)?;
        replay.inputs.insert(
            "activation_cache".into(),
            output(&dump, "activation_cache")?,
        );
        assert_eq!(
            run_verb(&replay, "backward-from-cache", true)?
                .status
                .code(),
            Some(0),
            "{}",
            replay.report()?
        );
        for role in ["backward_output", "gradient_snapshot"] {
            assert_eq!(output(&replay, role)?, output(&direct, role)?);
        }
    }
    // Then: The dump preserves the original numerical producer tuple, not a new dump producer.
    assert!(dump.report()?.contains("\"producer_verb\":\"forward\""));
    assert!(dump.report()?.contains("\"verb\":\"dump-activations\""));
    let mut original = crate::source_context::parse_json(producer.report()?.as_bytes())?;
    let mut republished = crate::source_context::parse_json(dump.report()?.as_bytes())?;
    use crate::report_mutation::field;
    assert_eq!(
        field(field(&mut original, "provenance")?, "snapshots")?,
        field(field(&mut republished, "provenance")?, "snapshots")?
    );
    Ok(())
}

#[rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_match_monolithic_update_when_apply_consumes_real_cached_backward(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: Actual initial optimizer state and a separately executed forward/cache/backward chain.
    let reference = crate::training_fixture::new(bf16, false, false)?;
    let mut producer = configuration_copy(&reference)?;
    producer
        .inputs
        .retain(|role, _| ["parameters", "input", "target"].contains(&role.as_str()));
    produce(&mut producer)?;
    let gradients = compare_backward(&producer)?;
    let mut apply = configuration_copy(&reference)?;
    apply.inputs.remove("input");
    apply.inputs.remove("target");
    apply.inputs.insert(
        "gradient_snapshot".into(),
        output(&gradients, "gradient_snapshot")?,
    );
    apply.inputs.insert(
        "gradient_snapshot_report".into(),
        gradients.report()?.into_bytes(),
    );
    apply.outputs = [
        "next_parameters",
        "next_optimizer_state",
        "next_optimizer_state_tensorpack",
        "next_neuron_reset_ledger",
    ]
    .map(str::to_owned)
    .to_vec();
    // When: Isolated apply and ordinary monolithic train-step use identical source transactions.
    assert_eq!(
        run_verb(&apply, "apply-optimizer", false)?.status.code(),
        Some(0),
        "{}",
        apply.report()?
    );
    assert_eq!(
        crate::training_fixture::run(&reference, true)?
            .status
            .code(),
        Some(0)
    );
    // Then: All update bytes, including the phase-stable next generation, agree exactly.
    for role in &apply.outputs {
        assert_eq!(output(&apply, role)?, output(&reference, role)?, "{role}");
    }
    Ok(())
}

#[rstest]
#[case::foreign_build("build", 2)]
#[case::stale_configuration("configuration_sha256", 2)]
#[case::stale_generation("parameter_generation_id", 2)]
#[case::stale_fingerprint("parameter_fingerprint_sha256", 2)]
#[case::wrong_inventory("records_sha256", 4)]
#[case::unknown_report_field("unknown", 4)]
#[case::malformed_cache("cache", 2)]
#[case::missing_report("missing_report", 2)]
#[case::unexpected_input("input", 2)]
#[case::nonfinite_target("target", 3)]
#[case::numerical_overflow("overflow_target", 3)]
fn should_publish_no_partial_outputs_when_cached_authority_or_target_is_invalid(
    #[case] mutation: &str,
    #[case] exit: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: A real producer report/cache with one independently authenticated bad claim or input.
    let mut producer = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    produce(&mut producer)?;
    let original = output(&producer, "activation_cache")?;
    let mut consumer = cached_consumer(&producer)?;
    mutate(&mut consumer, mutation)?;
    // When: The exact cached route validates before publishing any outputs.
    let process = run_verb(&consumer, "backward-from-cache", true)?;
    // Then: The refusal is classified, publication remains atomic and original cache bytes remain immutable.
    assert_eq!(
        process.status.code(),
        Some(exit),
        "{mutation}: {}",
        consumer.report()?
    );
    assert_eq!(consumer.output_names()?, ["report.json"]);
    assert_eq!(output(&producer, "activation_cache")?, original);
    if mutation == "overflow_target" {
        assert!(
            consumer
                .report()?
                .contains("was consumed by numerical backward execution")
        );
    }
    Ok(())
}

fn mutate(consumer: &mut Fixture, mutation: &str) -> Result<(), Box<dyn Error>> {
    match mutation {
        "cache" => {
            consumer
                .inputs
                .insert("activation_cache".into(), b"bad cache".to_vec());
        }
        "missing_report" => {
            consumer.inputs.remove("activation_cache_report");
        }
        "input" => {
            consumer.inputs.insert(
                "input".into(),
                crate::fixture::binary32_pack("input", &[2, 2], &[0.0; 4])?,
            );
        }
        "target" | "overflow_target" => {
            consumer.inputs.insert(
                "target".into(),
                crate::fixture::binary32_pack(
                    "target",
                    &[2, 2],
                    &[if mutation == "target" {
                        f32::NAN
                    } else {
                        f32::MAX
                    }; 4],
                )?,
            );
        }
        _ => {
            let report = String::from_utf8(consumer.inputs["activation_cache_report"].clone())?;
            let changed = if mutation == "unknown" {
                report.replacen('{', "{\"aaa\":true,", 1)
            } else {
                change_report_digest(
                    &report,
                    if mutation == "build" {
                        "tree"
                    } else {
                        mutation
                    },
                )?
            };
            consumer
                .inputs
                .insert("activation_cache_report".into(), changed.into_bytes());
        }
    }
    Ok(())
}

#[rstest]
#[case::backward_output("backward_output.tensorpack", false)]
#[case::backward_report("report.json", false)]
#[case::dump_output("activation_cache.tensorpack", true)]
fn should_preserve_existing_destination_without_partial_cache_consumer_publication(
    #[case] occupied: &str,
    #[case] dump: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: A complete valid cache consumer with an already occupied late output/report path.
    let mut producer = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    produce(&mut producer)?;
    let mut consumer = cached_consumer(&producer)?;
    let verb = if dump {
        crate::cache_republication_cases::configure_dump(&mut consumer)?;
        "dump-activations"
    } else {
        "backward-from-cache"
    };
    let path = consumer.root.join("outputs").join(occupied);
    std::fs::write(&path, b"existing bytes")?;
    // When: The normal create-once publisher encounters the occupied destination.
    let process = run_verb(&consumer, verb, true)?;
    // Then: No sibling output or replacement report is committed and existing bytes survive.
    assert_eq!(process.status.code(), Some(4));
    assert_eq!(std::fs::read(&path)?, b"existing bytes");
    assert_eq!(consumer.output_names()?, [occupied]);
    Ok(())
}

fn change_report_digest(report: &str, key: &str) -> Result<String, Box<dyn Error>> {
    let prefix = format!("\"{key}\":\"");
    let start = report.find(&prefix).ok_or("digest")? + prefix.len();
    let mut changed = report.to_owned();
    changed.replace_range(
        start..start + 1,
        if &report[start..start + 1] == "a" {
            "b"
        } else {
            "a"
        },
    );
    Ok(changed)
}
