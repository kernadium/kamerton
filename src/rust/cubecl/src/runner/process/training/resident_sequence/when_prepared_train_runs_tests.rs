//! Transfer-layer download and upload controls driven through shipped `PreparedTrain::run`/`finish`.

use super::{PreparedTrain, TrainCaptureContext};
use crate::engine::{CubeClRuntimeRoute, initialize};
use crate::optimizer::{
    OptimizerNeuronResetGenerationLedger, create_state, dump_state as dump_optimizer_state,
    dump_state_tensorpack,
};
use crate::runner::process::graph_tensors::binary32_record;
use crate::runner::process::train_application::admit_inputs;
use crate::runner::when_training_payloads_remain_resident_tests::configuration as resident_configuration;
use crate::transfer_observation::{Counts, take};
use crate::{CubeClOptimizerAllocationPort, dump_state};
use cubecl::cpu::CpuDevice;
use kamerton_configuration::{
    AdmittedConfiguration, AuthenticatedInitializationInput, InitializationRecord, LossIdentity,
    OptimizerVariant,
};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::{
    ordinary_session::PreparedSession,
    request_roles::train_sequence::{
        self,
        test_fixtures::{
            INITIALIZATION, OPTIMIZER_STATE, PROTOCOL, TENSORPACK, admit_in_memory_train_fixture,
            artifact_reference, repeat_step_pairs,
        },
    },
};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::error::Error;

pub(in crate::runner::process) type FixtureEntry =
    (&'static str, (&'static str, &'static str), Vec<u8>);

fn admit_init_configuration(
    configuration: &AdmittedConfiguration,
) -> Result<(AdmittedConfiguration, AuthenticatedInitializationInput), Box<dyn Error>> {
    let init_record_cfg = kamerton_configuration::ConfigurationRecord::new(
        *configuration.model_configuration(),
        configuration.optimizer_configuration().copied(),
        configuration.execution_configuration().clone(),
        None,
    );
    let init_cfg_bytes = kamerton_configuration::serialize_configuration(&init_record_cfg)?;
    let init_configuration = AdmittedConfiguration::admit(
        &init_cfg_bytes,
        init_cfg_bytes.len() as u64,
        &sha256_hex(&init_cfg_bytes),
    )?;
    let seed_bytes = br#"{"parameter_seed":"0x0000000000000123"}"#;
    let seed = AuthenticatedInitializationInput::admit(
        seed_bytes,
        seed_bytes.len() as u64,
        &sha256_hex(seed_bytes),
    )?;
    Ok((init_configuration, seed))
}

pub(in crate::runner::process) fn initialize_entries(
    variant: OptimizerVariant,
    dtype: &str,
    loss: &str,
) -> Result<(AdmittedConfiguration, Vec<FixtureEntry>), Box<dyn Error>> {
    let width = if variant == OptimizerVariant::AdamW32 {
        2
    } else {
        64
    };
    let device = cubecl::Device::Cpu(CpuDevice);
    let configuration = resident_configuration(width, variant, dtype, loss)?;
    let (init_configuration, seed) = admit_init_configuration(&configuration)?;
    let initial_engine = initialize(&device, &init_configuration, &seed)?;
    let parameters = dump_state(&initial_engine)?.into_parts().0;
    let port = CubeClOptimizerAllocationPort::new(&initial_engine);
    let optimizer_configuration = init_configuration
        .optimizer_configuration()
        .ok_or("optimizer absent")?;
    let initial_state = create_state(
        optimizer_configuration,
        init_configuration.model_configuration(),
        initial_engine.parameter_registry(),
        &port,
    )?;
    let initial_opt_tp = dump_state_tensorpack(
        &init_configuration,
        initial_engine.parameter_registry(),
        &initial_state,
        &port,
    )?;
    let init_record = InitializationRecord::create(
        init_configuration.model_configuration(),
        &seed,
        artifact_reference("initial_parameters", TENSORPACK, &parameters),
        initial_engine.parameter_generation_id().as_str(),
        Some(artifact_reference(
            "initial_optimizer_state_tensorpack",
            TENSORPACK,
            &initial_opt_tp,
        )),
    )?;
    let init_bytes = init_record.serialize()?;
    let ledger = OptimizerNeuronResetGenerationLedger::root(&init_record.sha256()?)?;
    let final_opt = dump_optimizer_state(
        &init_configuration,
        initial_engine.parameter_registry(),
        &initial_state,
        &ledger,
        &port,
    )?;
    let (descriptor, state_tp, ledger_bytes, _, _) = final_opt.into_parts();
    let entries = vec![
        (
            "freeze_selection",
            PROTOCOL,
            br#"{"frozen_cohort_ordinals":[]}"#.to_vec(),
        ),
        ("initialization_record", INITIALIZATION, init_bytes),
        ("neuron_reset_ledger", OPTIMIZER_STATE, ledger_bytes),
        ("optimizer_state_tensorpack", TENSORPACK, state_tp),
        ("optimizer_state", OPTIMIZER_STATE, descriptor),
        ("parameters", TENSORPACK, parameters),
    ];
    Ok((configuration, entries))
}

pub(in crate::runner::process) fn encode_pair(
    configuration: &AdmittedConfiguration,
    ordinal: usize,
) -> Result<(Vec<u8>, Vec<u8>), Box<dyn Error>> {
    let width = u64::try_from(configuration.model_configuration().input_width())?;
    let shape = TensorShape::new(&[1, width])?;
    let input_values: Vec<f32> = (0..width)
        .map(|i| (i as f32 + ordinal as f32 - 0.5) / 256.0)
        .collect();
    let input = encode_tensorpack(vec![
        binary32_record("input", &shape, &input_values).map_err(|failure| failure.message)?,
    ])?;
    let target = match configuration
        .workload_configuration()
        .ok_or("workload")?
        .loss_identity()
        .ok_or("loss")?
    {
        LossIdentity::MeanSquaredError => {
            let values = vec![0.125_f32; usize::try_from(width)?];
            encode_tensorpack(vec![
                binary32_record("target", &shape, &values).map_err(|failure| failure.message)?,
            ])?
        }
        LossIdentity::SoftmaxCrossEntropy => {
            let class_word = (ordinal as u32 % width as u32).to_le_bytes().to_vec();
            let record = TensorRecord::new(
                TensorName::parse("target")?,
                ElementDataType::Unsigned32,
                vec![1],
                class_word,
            )?;
            encode_tensorpack(vec![record])?
        }
    };
    Ok((input, target))
}

fn capture_prepared_train(
    configuration: &AdmittedConfiguration,
    entries: &[FixtureEntry],
    pair_packs: &[(Vec<u8>, Vec<u8>)],
    cyclic_control: Option<&[u8]>,
) -> Result<PreparedTrain, Box<dyn Error>> {
    let fixture = admit_in_memory_train_fixture(
        "cubecl-prepared-train-transfer",
        "outputs",
        configuration,
        entries,
        pair_packs,
        cyclic_control,
    )?;
    let admission = train_sequence::admit_for_surface(&fixture.request, fixture.surface)?;
    let train_inputs = admit_inputs(
        &fixture.request,
        &fixture.authenticated,
        &admission.configuration,
        admission.steps,
    )
    .map_err(|failure| failure.message)?;
    let device = cubecl::Device::Cpu(CpuDevice);
    let mut source = None;
    PreparedTrain::capture(
        &device,
        TrainCaptureContext {
            route: CubeClRuntimeRoute::CpuDiagnostic,
            request: &fixture.request,
            authenticated: &fixture.authenticated,
        },
        admission.configuration,
        train_inputs,
        fixture.work,
        &mut source,
    )
    .map_err(|failure| failure.message.into())
}

#[rstest::rstest]
#[case::bf16_hybrid_mse(
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    "bf16",
    "mean_squared_error"
)]
#[case::fp32_adamw_ce(OptimizerVariant::AdamW32, "fp32", "softmax_cross_entropy")]
fn should_defer_scalar_loss_and_count_uploads_across_shipped_prepared_train_run_and_finish(
    #[case] variant: OptimizerVariant,
    #[case] dtype: &str,
    #[case] loss: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: identical shipped PreparedTrain owners for cyclic (K=2, L=2^31-1) vs unrolled (6 steps).
    let (configuration, entries) = initialize_entries(variant, dtype, loss)?;
    let pair0 = encode_pair(&configuration, 0)?;
    let pair1 = encode_pair(&configuration, 1)?;
    let cyclic_pairs = vec![pair0.clone(), pair1.clone()];
    let unrolled_pairs = repeat_step_pairs(&pair0, &pair1, 6);
    let control = br#"{"schema":"kamerton.train-sequence-control/v1","step_count":2147483647}"#;
    let mut cyclic =
        capture_prepared_train(&configuration, &entries, &cyclic_pairs, Some(control))?;
    let mut unrolled = capture_prepared_train(&configuration, &entries, &unrolled_pairs, None)?;

    // When: cyclic PreparedTrain::run executes [1, 2, 3] = 6 wrapped steps with no mid-step resets.
    let _ = take();
    for (increment, expected_total) in [(1, 1), (2, 3), (3, 6)] {
        let completed = cyclic.run(increment).map_err(|failure| failure.message)?;
        assert_eq!(completed, expected_total);
    }
    let cyclic_run_counts = take();
    let (cyclic_members, _) = cyclic.finish().map_err(|failure| failure.message)?;
    let cyclic_finish_counts = take();

    // And: unrolled exact PreparedTrain::run executes the identical 6 steps eagerly as control.
    assert_eq!(unrolled.run(6).map_err(|failure| failure.message)?, 6);
    let eager_run_counts = take();
    let (unrolled_members, _) = unrolled.finish().map_err(|failure| failure.message)?;
    let _ = take();

    // Then: cyclic RUN reads 0 scalar losses (6 eager control reads), uploads graph tensors
    // (2 MSE or 3 CE) + 1 active-cohort mask + 2 q8 codebooks (q8 only) per step, cyclic FINISH
    // reads exactly 1 scalar loss plus state dumps, and final artifacts match.
    let graph_uploads = if loss == "mean_squared_error" { 2 } else { 3 };
    let codebook_uploads = match variant {
        OptimizerVariant::AdamW32 => 0,
        OptimizerVariant::HybridBlockwiseAdamW8Bit => 2,
    };
    let expected_uploads = 6 * (graph_uploads + 1 + codebook_uploads);
    assert_eq!(
        cyclic_run_counts,
        Counts {
            host_uploads: expected_uploads,
            ..Default::default()
        }
    );
    assert_eq!(cyclic_finish_counts.scalar_losses, 1);
    assert_eq!(cyclic_finish_counts.graph_payloads, 0);
    assert_eq!(cyclic_finish_counts.host_uploads, 0);
    assert!(
        cyclic_finish_counts.parameter_payloads > 0 && cyclic_finish_counts.optimizer_payloads > 0
    );
    assert_eq!(
        eager_run_counts,
        Counts {
            scalar_losses: 6,
            host_uploads: expected_uploads,
            ..Default::default()
        }
    );
    assert_eq!(cyclic_members, unrolled_members);
    Ok(())
}
