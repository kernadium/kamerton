//! Transfer-layer download and upload controls driven through shipped `PreparedTrain::run`/`finish`.

use super::PreparedTrain;
use crate::process::graph;
use crate::transfer_observation::{Counts, take};
use crate::{BurnTrainingState, dump_optimizer_state, dump_state};
use kamerton_configuration::{
    AdmittedConfiguration, InitializationRecord, LossIdentity, OptimizerVariant,
    configuration_sha256, parse_configuration, validate_configuration,
};
use kamerton_contracts::v1::ElementDataType;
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
use std::error::Error;

pub(in crate::process) struct InitializedArtifacts {
    pub(in crate::process) configuration: AdmittedConfiguration,
    pub(in crate::process) entries: Vec<(&'static str, (&'static str, &'static str), Vec<u8>)>,
}

fn admitted_configuration(
    variant: OptimizerVariant,
    loss: &str,
    dtype: &str,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let base = crate::backend_adapter::training_configuration(variant)?;
    let current = match base
        .workload_configuration()
        .ok_or("workload")?
        .loss_identity()
        .ok_or("loss")?
    {
        LossIdentity::MeanSquaredError => "mean_squared_error",
        LossIdentity::SoftmaxCrossEntropy => "softmax_cross_entropy",
    };
    let bytes = String::from_utf8(base.serialize()?)?
        .replace(current, loss)
        .into_bytes();
    let identity = configuration_sha256(&bytes);
    let configured =
        validate_configuration(parse_configuration(&bytes, bytes.len() as u64, &identity)?)?;
    crate::test_support::with_execution(
        configured,
        &crate::engine::when_cpu_graph_is_executed_tests::execution(dtype),
    )
}

pub(in crate::process) fn initialize_artifacts(
    variant: OptimizerVariant,
    loss: &str,
    dtype: &str,
) -> Result<InitializedArtifacts, Box<dyn Error>> {
    let configuration = admitted_configuration(variant, loss, dtype)?;
    let seed = crate::test_support::initialization_input(0x123)?;
    let engine = crate::engine::initialize_selected_unregistered(&configuration, &seed)?;
    let parameters = dump_state(&engine)?.into_parts().0;
    let state =
        crate::test_support::training_state(admitted_configuration(variant, loss, dtype)?, engine)?;
    let dumped = dump_optimizer_state(&state)?;
    let initial_state_tp = dumped.state_tensorpack_bytes().to_vec();
    let init_record = InitializationRecord::create(
        configuration.model_configuration(),
        &seed,
        artifact_reference("initial_parameters", TENSORPACK, &parameters),
        state.engine().parameter_generation_id().as_str(),
        Some(artifact_reference(
            "initial_optimizer_state_tensorpack",
            TENSORPACK,
            &initial_state_tp,
        )),
    )?;
    let init_bytes = init_record.serialize()?;
    let init_sha = sha256_hex(&init_bytes);
    let fresh_engine = crate::engine::initialize_selected_unregistered(&configuration, &seed)?;
    let fresh_state = BurnTrainingState::new(
        admitted_configuration(variant, loss, dtype)?,
        fresh_engine,
        init_record,
        &init_sha,
    )?;
    let fresh_opt = dump_optimizer_state(&fresh_state)?;
    let entries = vec![
        ("parameters", TENSORPACK, parameters),
        (
            "optimizer_state",
            OPTIMIZER_STATE,
            fresh_opt.descriptor_bytes().to_vec(),
        ),
        (
            "optimizer_state_tensorpack",
            TENSORPACK,
            fresh_opt.state_tensorpack_bytes().to_vec(),
        ),
        (
            "neuron_reset_ledger",
            OPTIMIZER_STATE,
            fresh_opt.neuron_reset_ledger_bytes().to_vec(),
        ),
        ("initialization_record", INITIALIZATION, init_bytes),
        (
            "freeze_selection",
            PROTOCOL,
            br#"{"frozen_cohort_ordinals":[]}"#.to_vec(),
        ),
    ];
    Ok(InitializedArtifacts {
        configuration,
        entries,
    })
}

pub(in crate::process) fn step_pair_packs(
    configuration: &AdmittedConfiguration,
    ordinal: usize,
) -> Result<(Vec<u8>, Vec<u8>), Box<dyn Error>> {
    let model = configuration.model_configuration();
    let workload = configuration.workload_configuration().ok_or("workload")?;
    let batch = u64::try_from(workload.batch_size())?;
    let input_width = u64::try_from(model.input_width())?;
    let output_width = u64::try_from(model.output_width())?;
    let input_values: Vec<u8> = (0..(batch * input_width))
        .flat_map(|i| (((i % 7) as f32 + ordinal as f32 - 3.0) * 0.125).to_le_bytes())
        .collect();
    let input = graph::encode(
        "input",
        ElementDataType::Binary32,
        &[batch, input_width],
        input_values,
    )
    .map_err(|(_, reason)| reason)?;
    let target = match workload.loss_identity().ok_or("loss")? {
        LossIdentity::MeanSquaredError => {
            let values: Vec<u8> = (0..(batch * output_width))
                .flat_map(|i| (((i % 5) as f32 - 2.0) * 0.25).to_le_bytes())
                .collect();
            graph::encode(
                "target",
                ElementDataType::Binary32,
                &[batch, output_width],
                values,
            )
            .map_err(|(_, reason)| reason)?
        }
        LossIdentity::SoftmaxCrossEntropy => {
            let classes: Vec<u8> = (0..batch)
                .flat_map(|i| {
                    (((i as usize + ordinal) % output_width as usize) as u32).to_le_bytes()
                })
                .collect();
            graph::encode("target", ElementDataType::Unsigned32, &[batch], classes)
                .map_err(|(_, reason)| reason)?
        }
    };
    Ok((input, target))
}

fn build_prepared_train(
    artifacts: &InitializedArtifacts,
    pair_packs: &[(Vec<u8>, Vec<u8>)],
    cyclic_control: Option<&[u8]>,
) -> Result<PreparedTrain, Box<dyn Error>> {
    let fixture = admit_in_memory_train_fixture(
        "burn-prepared-train-transfer",
        "out",
        &artifacts.configuration,
        &artifacts.entries,
        pair_packs,
        cyclic_control,
    )?;
    let admission = train_sequence::admit_for_surface(&fixture.request, fixture.surface)?;
    let mut source = None;
    PreparedTrain::new_session(
        &fixture.request,
        &fixture.authenticated,
        admission.configuration,
        &admission.steps,
        fixture.work,
        &mut source,
    )
    .map_err(|(_, reason)| reason.into())
}

#[rstest::rstest]
#[case::bf16_hybrid_mse(
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    "mean_squared_error",
    "bf16"
)]
#[case::fp32_adamw_ce(OptimizerVariant::AdamW32, "softmax_cross_entropy", "fp32")]
fn should_defer_scalar_loss_and_count_uploads_across_shipped_prepared_train_run_and_finish(
    #[case] variant: OptimizerVariant,
    #[case] loss: &str,
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: identical shipped PreparedTrain owners for cyclic (K=2, L=2^31-1) vs unrolled (6 steps).
    let artifacts = initialize_artifacts(variant, loss, dtype)?;
    let pair0 = step_pair_packs(&artifacts.configuration, 0)?;
    let pair1 = step_pair_packs(&artifacts.configuration, 1)?;
    let cyclic_pairs = vec![pair0.clone(), pair1.clone()];
    let unrolled_pairs = repeat_step_pairs(&pair0, &pair1, 6);
    let control = br#"{"schema":"kamerton.train-sequence-control/v1","step_count":2147483647}"#;
    let mut cyclic = build_prepared_train(&artifacts, &cyclic_pairs, Some(control))?;
    let mut unrolled = build_prepared_train(&artifacts, &unrolled_pairs, None)?;

    // When: cyclic PreparedTrain::run executes [1, 2, 3] = 6 wrapped steps with no mid-step resets.
    take();
    assert_eq!(cyclic.run(1).map_err(|(_, reason)| reason)?, 1);
    assert_eq!(cyclic.run(2).map_err(|(_, reason)| reason)?, 3);
    assert_eq!(cyclic.run(3).map_err(|(_, reason)| reason)?, 6);
    let cyclic_run_counts = take();
    let (cyclic_products, _) = cyclic.finish().map_err(|(_, reason)| reason)?;
    let cyclic_finish_counts = take();

    // And: unrolled exact PreparedTrain::run executes the identical 6 steps eagerly as control.
    assert_eq!(unrolled.run(6).map_err(|(_, reason)| reason)?, 6);
    let eager_run_counts = take();
    let (unrolled_products, _) = unrolled.finish().map_err(|(_, reason)| reason)?;
    let _ = take();

    // Then: cyclic RUN reads 0 scalar losses (6 eager control reads), uploads 2 pair tensors plus
    // 1 + P cohort-activity masks per step (plus 2 one-time OnceCell q8 codebooks on step 0 under
    // hybrid_blockwise_adamw8bit), cyclic FINISH reads 1 scalar loss plus state dumps, and final
    // artifacts match.
    let parameter_count = usize::try_from(
        kamerton_configuration::ParameterShapePlan::new(
            artifacts.configuration.model_configuration(),
        )
        .parameter_count(),
    )?;
    let one_time_codebooks = match variant {
        OptimizerVariant::AdamW32 => 0,
        OptimizerVariant::HybridBlockwiseAdamW8Bit => 2,
    };
    let expected_uploads = 6 * (2 + 1 + parameter_count) + one_time_codebooks;
    assert_eq!(
        cyclic_run_counts,
        Counts {
            host_uploads: expected_uploads,
            ..Counts::default()
        }
    );
    assert_eq!(cyclic_finish_counts.scalar_losses, 1);
    assert_eq!(cyclic_finish_counts.predictions, 0);
    assert_eq!(cyclic_finish_counts.host_uploads, 0);
    assert!(cyclic_finish_counts.parameters > 0 && cyclic_finish_counts.optimizer > 0);
    assert_eq!(
        eager_run_counts,
        Counts {
            scalar_losses: 6,
            host_uploads: expected_uploads,
            ..Counts::default()
        }
    );
    assert_eq!(cyclic_products, unrolled_products);
    Ok(())
}
