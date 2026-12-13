//! End-to-end CPU CLI verb parity chains: cache dump/backward, apply-optimizer vs train-step, and reset.

use super::{CPU_EXECUTION, ProcessDirectory};
use kamerton_configuration::{LossIdentity, OptimizerVariant};
use std::{error::Error, fs};

#[path = "when_ordinary_verbs_are_chained/harness.rs"]
mod harness;
use harness::{
    INIT_TRAIN_OUT, NEXT_STATE, RESET_OUT, StateTuple, TRAIN_STEP_OUT, VerbConfig, build_config,
    f32_tensor, read_out, report_update_counts, run_verb, seed_bytes, u32_class_target,
};

#[rstest::rstest]
#[case::bf16("bf16")]
#[case::fp32("fp32")]
fn should_republish_activation_cache_and_match_direct_backward_from_cache(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: CPU initialized parameters, a loss-enabled forward cache, and matching batch tensors.
    let cfg_null = build_config(dtype, None, None)?;
    let cfg_mse = build_config(dtype, None, Some(LossIdentity::MeanSquaredError))?;
    let init = run_verb(
        "init",
        &cfg_null,
        &[("initialization_input", seed_bytes())],
        &["initialization_record", "initial_parameters"],
        0,
    )?;
    let params = read_out(&init, "initial_parameters")?;
    let batch = f32_tensor("input", [0.25, -0.5])?;
    let target = f32_tensor("target", [0.125, -0.25])?;
    let fwd = run_verb(
        "forward",
        &cfg_mse,
        &[
            ("parameters", &params),
            ("input", &batch),
            ("target", &target),
        ],
        &["output", "loss", "activation_cache"],
        0,
    )?;
    let cache = read_out(&fwd, "activation_cache")?;
    let fwd_report = fs::read(fwd.root.join("out/report.json"))?;

    // When: dump-activations republishes the cache, backward-from-cache consumes it, and direct backward runs.
    let dumped = run_verb(
        "dump-activations",
        &cfg_null,
        &[
            ("activation_cache", &cache),
            ("activation_cache_report", &fwd_report),
        ],
        &["activation_cache"],
        0,
    )?;
    let cached_bwd = run_verb(
        "backward-from-cache",
        &cfg_mse,
        &[
            ("activation_cache", &cache),
            ("activation_cache_report", &fwd_report),
            ("parameters", &params),
            ("target", &target),
        ],
        &["backward_output", "gradient_snapshot"],
        0,
    )?;
    let direct_bwd = run_verb(
        "backward",
        &cfg_mse,
        &[
            ("parameters", &params),
            ("input", &batch),
            ("target", &target),
        ],
        &["backward_output", "gradient_snapshot"],
        0,
    )?;

    // Then: dumped cache is byte-identical, cached and direct backward match bit-for-bit, and refusals hold.
    assert_eq!(read_out(&dumped, "activation_cache")?, cache);
    assert_eq!(
        read_out(&cached_bwd, "backward_output")?,
        read_out(&direct_bwd, "backward_output")?
    );
    assert_eq!(
        read_out(&cached_bwd, "gradient_snapshot")?,
        read_out(&direct_bwd, "gradient_snapshot")?
    );
    assert_cache_refusals(&cfg_null, &cfg_mse, &cache, &fwd_report, &params, &target)
}

fn assert_cache_refusals(
    cfg_null: &VerbConfig,
    cfg_mse: &VerbConfig,
    cache: &[u8],
    fwd_report: &[u8],
    params: &[u8],
    target: &[u8],
) -> Result<(), Box<dyn Error>> {
    let mut tampered = cache.to_vec();
    tampered[0] ^= 0xff;
    let refused_dump = run_verb(
        "dump-activations",
        cfg_null,
        &[
            ("activation_cache", &tampered),
            ("activation_cache_report", fwd_report),
        ],
        &["activation_cache"],
        2,
    )?;
    assert_eq!(fs::read_dir(refused_dump.root.join("out"))?.count(), 1);
    let refused_diag = run_verb(
        "backward-from-cache",
        cfg_mse,
        &[
            ("activation_cache", cache),
            ("activation_cache_report", fwd_report),
            ("parameters", params),
            ("target", target),
            ("diagnostic_capture_selection", b"{}"),
        ],
        &["backward_output", "gradient_snapshot", "diagnostic_capture"],
        1,
    )?;
    assert_eq!(fs::read_dir(refused_diag.root.join("out"))?.count(), 1);
    Ok(())
}

#[rstest::rstest]
#[case::bf16_adamw32("bf16", OptimizerVariant::AdamW32)]
#[case::fp32_hybrid_q8("fp32", OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_match_apply_optimizer_and_train_step_then_chain_reset_and_resumed_step(
    #[case] dtype: &str,
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: initialized optimizer state, frozen cohort 0, and one finite MSE training pair.
    let cfg_null = build_config(dtype, Some(variant), None)?;
    let cfg_mse = build_config(dtype, Some(variant), Some(LossIdentity::MeanSquaredError))?;
    let init = run_verb(
        "init",
        &cfg_null,
        &[("initialization_input", seed_bytes())],
        &INIT_TRAIN_OUT,
        0,
    )?;
    let init_record = read_out(&init, "initialization_record")?;
    let state0 = StateTuple::from_init(&init)?;
    let batch = f32_tensor("input", [0.25, -0.5])?;
    let target = f32_tensor("target", [0.125, -0.25])?;
    let freeze = br#"{"frozen_cohort_ordinals":["0"]}"#;

    // When: backward + apply-optimizer and train-step execute from identical initial state.
    let bwd = run_verb(
        "backward",
        &cfg_mse,
        &[
            ("parameters", &state0.params),
            ("input", &batch),
            ("target", &target),
        ],
        &["backward_output", "gradient_snapshot"],
        0,
    )?;
    let grad_snap = read_out(&bwd, "gradient_snapshot")?;
    let bwd_report = fs::read(bwd.root.join("out/report.json"))?;
    let mut apply_in = state0.base_inputs(&init_record);
    apply_in.extend([
        ("freeze_selection", freeze.as_slice()),
        ("gradient_snapshot", grad_snap.as_slice()),
        ("gradient_snapshot_report", bwd_report.as_slice()),
    ]);
    let applied = run_verb("apply-optimizer", &cfg_mse, &apply_in, &NEXT_STATE, 0)?;
    let mut step_in = state0.base_inputs(&init_record);
    step_in.extend([
        ("freeze_selection", freeze.as_slice()),
        ("input", batch.as_slice()),
        ("target", target.as_slice()),
    ]);
    let step1 = run_verb("train-step", &cfg_mse, &step_in, &TRAIN_STEP_OUT, 0)?;

    // Then: apply-optimizer and train-step emit bit-for-bit identical next state; reset + resumed step chain.
    for role in NEXT_STATE {
        assert_eq!(read_out(&applied, role)?, read_out(&step1, role)?, "{role}");
    }
    assert_eq!(read_out(&step1, "gradient_snapshot")?, grad_snap);
    assert_eq!(report_update_counts(&applied)?, ("0".into(), "1".into()));
    assert_eq!(report_update_counts(&step1)?, ("0".into(), "1".into()));
    assert_reset_and_resumed_step(&cfg_null, &cfg_mse, &init_record, &step1, &batch, &target)
}

fn assert_reset_and_resumed_step(
    cfg_null: &VerbConfig,
    cfg_mse: &VerbConfig,
    init_record: &[u8],
    step1: &ProcessDirectory,
    batch: &[u8],
    target: &[u8],
) -> Result<(), Box<dyn Error>> {
    let state1 = StateTuple::from_next(step1)?;
    let step1_report = fs::read(step1.root.join("out/report.json"))?;
    let reset_sel = br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"1"}]}"#;
    let mut reset_in = state1.base_inputs(init_record);
    reset_in.extend([
        ("parameter_state_report", step1_report.as_slice()),
        ("reset_selection", reset_sel.as_slice()),
    ]);
    let reset = run_verb("reset-neurons", cfg_null, &reset_in, &RESET_OUT, 0)?;
    let after = StateTuple::from_next(&reset)?;
    let reset_event = read_out(&reset, "neuron_reset_event")?;
    let reset_report = fs::read(reset.root.join("out/report.json"))?;
    assert_ne!(after.params, state1.params);
    assert!(!reset_event.is_empty());

    let empty_freeze = br#"{"frozen_cohort_ordinals":[]}"#;
    let mut resume_in = after.base_inputs(init_record);
    resume_in.extend([
        ("freeze_selection", empty_freeze.as_slice()),
        ("parameter_state_report", reset_report.as_slice()),
        ("input", batch),
        ("target", target),
    ]);
    let refused = run_verb("train-step", cfg_mse, &resume_in, &TRAIN_STEP_OUT, 2)?;
    assert_eq!(fs::read_dir(refused.root.join("out"))?.count(), 1);
    resume_in.push(("last_reset_event", reset_event.as_slice()));
    let step2 = run_verb("train-step", cfg_mse, &resume_in, &TRAIN_STEP_OUT, 0)?;
    assert_eq!(report_update_counts(&step2)?, ("1".into(), "2".into()));
    Ok(())
}

#[test]
fn should_evaluate_softmax_cross_entropy_forward_and_refuse_invalid_class_or_diagnostic_capture()
-> Result<(), Box<dyn Error>> {
    // Given: initialized bf16 parameters and softmax_cross_entropy class targets (valid and out-of-range).
    let cfg_null = build_config("bf16", Some(OptimizerVariant::AdamW32), None)?;
    let cfg_ce = build_config(
        "bf16",
        Some(OptimizerVariant::AdamW32),
        Some(LossIdentity::SoftmaxCrossEntropy),
    )?;
    let init = run_verb(
        "init",
        &cfg_null,
        &[("initialization_input", seed_bytes())],
        &INIT_TRAIN_OUT,
        0,
    )?;
    let init_record = read_out(&init, "initialization_record")?;
    let state0 = StateTuple::from_init(&init)?;
    let batch = f32_tensor("input", [0.25, -0.5])?;
    let valid_class = u32_class_target(1)?;
    let invalid_class = u32_class_target(2)?;

    // When: valid CE forward runs, out-of-range class target runs, and train-step requests diagnostic capture.
    let ok_fwd = run_verb(
        "forward",
        &cfg_ce,
        &[
            ("parameters", &state0.params),
            ("input", &batch),
            ("target", &valid_class),
        ],
        &["output", "loss"],
        0,
    )?;
    let bad_fwd = run_verb(
        "forward",
        &cfg_ce,
        &[
            ("parameters", &state0.params),
            ("input", &batch),
            ("target", &invalid_class),
        ],
        &["output", "loss"],
        2,
    )?;
    let mut diag_in = state0.base_inputs(&init_record);
    diag_in.extend([
        (
            "freeze_selection",
            br#"{"frozen_cohort_ordinals":[]}"#.as_slice(),
        ),
        ("diagnostic_capture_selection", b"{}".as_slice()),
        ("input", batch.as_slice()),
        ("target", valid_class.as_slice()),
    ]);
    let mut diag_out = TRAIN_STEP_OUT.to_vec();
    diag_out.push("diagnostic_capture");
    let diag_step = run_verb("train-step", &cfg_ce, &diag_in, &diag_out, 1)?;

    // Then: valid CE publishes output+loss; invalid class refuses with 2; diagnostic capture refuses with 1.
    assert!(!read_out(&ok_fwd, "loss")?.is_empty());
    assert_eq!(fs::read_dir(bad_fwd.root.join("out"))?.count(), 1);
    assert_eq!(fs::read_dir(diag_step.root.join("out"))?.count(), 1);
    Ok(())
}
