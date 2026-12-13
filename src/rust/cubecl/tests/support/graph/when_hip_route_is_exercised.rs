//! Bounded HIP correctness processes: fresh device initializations must be byte-identical, the
//! device's capabilities are executed there or refused when the device is not observed, and one
//! training lineage continues through apply-optimizer and adopting backward on the device.
//!
//! Present only in `hip` builds. It makes no timing or qualification claim.

use std::error::Error;

use super::capability_cases::{
    EVIDENCE, capabilities_request, predicate, repeat_capability_binding_matches,
};
use super::optimizer_update_cases::{VARIANTS, optimizer};
use super::process_fixture::{BFLOAT16_REQUESTED_EXECUTION, ProcessDirectory, REQUESTED_EXECUTION};
use super::training_chain::{StatePaths, TrainingChain};
use super::training_init;

const HIP_ROUTE: &str = "rust_cubecl.cubecl_hip.project_owned_cubecl";

const TRAINING_OUTPUTS: [&str; 5] = [
    "outputs/initial_parameters.bin",
    "outputs/initialization_record.bin",
    "outputs/initial_optimizer_state_tensorpack.bin",
    "outputs/initial_neuron_reset_ledger.bin",
    "outputs/initial_optimizer_state.bin",
];

#[test]
fn should_publish_identical_lineage_when_fresh_training_init_processes_use_the_hip_route()
-> Result<(), Box<dyn Error>> {
    for variant in ["adamw32", "hybrid_blockwise_adamw8bit"] {
        // Given: identical training init requests in two fresh HIP process directories.
        let first = ProcessDirectory::new()?;
        let second = ProcessDirectory::new()?;
        let (_, first_request, _) = training_init(&first, variant)?;
        let (_, second_request, _) = training_init(&second, variant)?;

        // When: each fresh process independently initializes the HIP lineage.
        let first_output = first.run("init", &first_request)?;
        let second_output = second.run("init", &second_request)?;

        // Then: initialization is repeatable, including the same-route optimizer descriptor.
        // Independent device/host-byte parity is checked by the native-owner integration cases.
        assert_eq!(first_output.status.code(), Some(0), "{variant}");
        assert_eq!(second_output.status.code(), Some(0), "{}", second.report()?);
        for relative in &TRAINING_OUTPUTS {
            assert_eq!(
                first.read(relative)?,
                second.read(relative)?,
                "{variant} {relative}"
            );
        }
    }
    Ok(())
}

#[test]
fn should_publish_directory_bound_equivalent_facts_when_fresh_processes_query_the_hip_device()
-> Result<(), Box<dyn Error>> {
    // Given: two fresh request directories holding the same HIP capabilities request.
    let first = ProcessDirectory::new()?;
    let second = ProcessDirectory::new()?;
    let request = capabilities_request();

    // When: one fresh process queries the HIP device in each.
    let outputs = [
        first.run("capabilities", &request)?,
        second.run("capabilities", &request)?,
    ];

    // Then: the device's observed architecture and executed presence are reported, and both
    // reports/evidence differ only by their authenticated query-directory binding.
    assert!(outputs.iter().all(|output| output.status.code() == Some(0)));
    let report = first.report()?;
    assert!(report.contains(r#""scheme":"hip_gcn_arch_name","value":"gfx"#));
    for (suffix, value) in [
        ("bf16.type_present", true),
        ("fp32.type_present", true),
        ("target_identity_observed", true),
    ] {
        assert!(
            report.contains(&predicate(HIP_ROUTE, suffix, value)),
            "{suffix}"
        );
    }
    for directory in [&first, &second] {
        eprintln!(
            "capability_query={} evidence={} report={}",
            directory.path("").display(),
            String::from_utf8(directory.read(EVIDENCE)?)?,
            directory.report()?,
        );
    }
    assert!(repeat_capability_binding_matches(&first, &second)?);
    Ok(())
}

#[test]
fn should_refuse_under_the_target_predicate_when_the_hip_device_is_not_observed()
-> Result<(), Box<dyn Error>> {
    // Given: HIP capabilities and init requests in processes to which no HIP device is visible.
    let query = ProcessDirectory::new()?;
    let init = ProcessDirectory::new()?;
    let (_, init_request, _) = training_init(&init, "adamw32")?;
    let hidden = [("HIP_VISIBLE_DEVICES", "99")];

    // When: the executable reaches the requested device for each verb.
    let outputs = [
        query.run_with_environment("capabilities", &capabilities_request(), &hidden)?,
        init.run_with_environment("init", &init_request, &hidden)?,
    ];

    // Then: both exit 5 under the evaluated-false target predicate and commit only the report.
    for (directory, output) in [&query, &init].into_iter().zip(&outputs) {
        let report = directory.report()?;
        assert_eq!(output.status.code(), Some(5), "{report}");
        assert!(report.contains("\"status\":\"capability_refused\""));
        assert!(report.contains("\"reason_code\":\"target_identity_not_observed\""));
        assert!(report.contains(&format!("{HIP_ROUTE}.target_identity_observed")));
        assert!(report.contains("\"outputs\":[]"));
    }
    assert!(!query.exists(EVIDENCE));
    assert!(!init.exists("outputs/initial_parameters.bin"));
    Ok(())
}

#[test]
fn should_continue_one_lineage_when_apply_optimizer_runs_on_the_hip_route()
-> Result<(), Box<dyn Error>> {
    for variant in VARIANTS {
        // Given: a lineage initialized on the HIP route.
        let chain = TrainingChain::initialized_in(&optimizer(variant), REQUESTED_EXECUTION)?;
        let mut report = None;
        let mut state = StatePaths::initial();
        for step in 1..=2 {
            // When: backward adopts the previous update and apply-optimizer runs on the device.
            let backward = chain.backward(step, &state.parameters, report.as_deref())?;
            let produced = chain.report(&format!("outputs/backward-{step}-report.json"))?;
            assert_eq!(
                backward.status.code(),
                Some(0),
                "{variant} {step}: {produced}"
            );
            let output = chain.apply(step, &state, &[])?;

            // Then: the update commits on the device route with one more update count.
            let applied = format!("outputs/apply-{step}-report.json");
            let text = chain.report(&applied)?;
            assert_eq!(output.status.code(), Some(0), "{variant} {step}: {text}");
            assert!(text.contains("\"backend_id\":\"cubecl_hip\""));
            assert!(text.contains(&format!("\"update_count\":\"{step}\"")));
            (report, state) = (Some(applied), StatePaths::after(step));
        }
    }
    Ok(())
}

#[test]
fn should_continue_training_reset_and_cached_backward_on_the_hip_route()
-> Result<(), Box<dyn Error>> {
    use super::{cache_lineage_cases::cache_update, reset_chain::reset_paths};
    for (execution, variant) in [
        (REQUESTED_EXECUTION, VARIANTS[0]),
        (BFLOAT16_REQUESTED_EXECUTION, VARIANTS[1]),
    ] {
        // Given: a physically initialized HIP lineage on the exact FP32 or BF16/q8 route.
        let chain = TrainingChain::initialized_in(&optimizer(variant), execution)?;
        let step = chain.train_step(1, &StatePaths::initial(), &[], &[])?;
        assert_eq!(
            step.status.code(),
            Some(0),
            "{}",
            chain.report("outputs/train-1-report.json")?
        );

        // When: train adopts the step, reset adopts train, and cached backward drives an update.
        let sequence = chain.train(
            2,
            &StatePaths::trained(1),
            (2, &[]),
            &[(
                "parameter_state_report",
                "outputs/train-1-report.json".to_owned(),
            )],
        )?;
        assert_eq!(
            sequence.status.code(),
            Some(0),
            "{}",
            chain.report("outputs/sequence-2-report.json")?
        );
        let reset = chain.reset(
            1,
            &StatePaths::sequence(2),
            &[(1, 2)],
            &[(
                "parameter_state_report",
                "outputs/sequence-2-report.json".to_owned(),
            )],
        )?;
        assert_eq!(
            reset.status.code(),
            Some(0),
            "{}",
            chain.report(&reset_paths(1).1)?
        );
        let authority = [
            ("last_reset_event", reset_paths(1).0),
            ("parameter_state_report", reset_paths(1).1),
        ];
        cache_update(&chain, 3, &StatePaths::reset(1), &authority)?;

        // Then: four updates remain on HIP, cached gradients equal complete backward, and dump
        // republishes the exact device-produced cache without graph execution or storage conversion.
        let applied = chain.report("outputs/apply-3-report.json")?;
        assert!(applied.contains("\"backend_id\":\"cubecl_hip\""));
        assert!(applied.contains("\"update_count\":\"4\""));
        let cache = "outputs/forward-3-activation_cache.bin";
        let dump = chain.dump_cache(1, cache, "outputs/forward-3-report.json", false)?;
        assert_eq!(
            dump.status.code(),
            Some(0),
            "{}",
            chain.report("outputs/dump-1-report.json")?
        );
        assert_eq!(chain.read(cache)?, chain.read("outputs/dump-1-cache.bin")?);
    }
    Ok(())
}
