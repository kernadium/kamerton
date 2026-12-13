//! Deterministic transaction authority binds original sources, policy and exact freeze selection.

use rstest::rstest;
use std::error::Error;

use super::super::apply_native_optimizer;
use super::native_optimizer_test_support::{configuration, fixture, freeze, gradients, snapshot};
use crate::configuration::OptimizerVariant;
use crate::engine;

#[rstest]
#[case::input(2.000_001, 0.5)]
#[case::target(2.0, 0.500_001)]
fn should_bind_original_binary32_content_when_bfloat16_gradients_are_identical(
    #[case] input: f32,
    #[case] target: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: different original inputs or targets that round to identical BF16 compute values.
    let mut first = fixture(OptimizerVariant::AdamW32, true)?;
    let mut second = fixture(OptimizerVariant::AdamW32, true)?;
    let first_gradient = gradients(&mut first, 2.0, 0.5)?;
    let second_gradient = gradients(&mut second, input, target)?;
    let bits = |gradient: &super::super::NativeOptimizerGradients| {
        gradient
            .result()
            .gradient_registry()
            .entries()
            .iter()
            .flat_map(|entry| entry.tensor().values().iter().map(|value| value.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&first_gradient), bits(&second_gradient));
    let frozen = freeze(&first, true)?;
    // When: identical numerical all-frozen updates commit from each original source.
    apply_native_optimizer(
        &mut first.engine,
        &mut first.optimizer,
        &first.configuration,
        &first_gradient,
        &frozen,
        &first.initialization_record,
    )?;
    apply_native_optimizer(
        &mut second.engine,
        &mut second.optimizer,
        &second.configuration,
        &second_gradient,
        &frozen,
        &second.initialization_record,
    )?;
    // Then: byte-identical parameters and equal update counts do not collapse distinct authority.
    assert_eq!(snapshot(&first)?.0.bytes(), snapshot(&second)?.0.bytes());
    assert_eq!(
        first
            .optimizer
            .optimizer_state()
            .cohort_ages()
            .update_count(),
        second
            .optimizer
            .optimizer_state()
            .cohort_ages()
            .update_count()
    );
    assert_ne!(
        first.engine.parameter_generation_id(),
        second.engine.parameter_generation_id()
    );
    Ok(())
}

#[test]
fn should_reproduce_generation_when_same_complete_transaction_is_replayed()
-> Result<(), Box<dyn Error>> {
    // Given: independently initialized identical owners and original source contents.
    let mut first = fixture(OptimizerVariant::AdamW32, false)?;
    let mut second = fixture(OptimizerVariant::AdamW32, false)?;
    // When: the same actual forward/backward and active optimizer composition runs twice.
    super::native_optimizer_test_support::apply(&mut first, false)?;
    super::native_optimizer_test_support::apply(&mut second, false)?;
    // Then: complete checkpoint generation, fingerprint, parameters, state and ledger agree exactly.
    assert_eq!(snapshot(&first)?, snapshot(&second)?);
    Ok(())
}

#[test]
fn should_refuse_unrelated_phase_configuration_without_changing_live_pair()
-> Result<(), Box<dyn Error>> {
    // Given: genuine gradients bound to one complete configuration and another compatible optimizer policy.
    let mut live = fixture(OptimizerVariant::AdamW32, false)?;
    let gradient = gradients(&mut live, 2.0, 0.5)?;
    let frozen = freeze(&live, true)?;
    let changed = configuration(OptimizerVariant::AdamW32, false, 0.02)?;
    let before = snapshot(&live)?;
    // When: the real source gradients are relabeled with that different complete configuration.
    let refused = apply_native_optimizer(
        &mut live.engine,
        &mut live.optimizer,
        &changed,
        &gradient,
        &frozen,
        &live.initialization_record,
    );
    // Then: configuration-bound provenance refuses before either owner changes.
    assert!(refused.is_err());
    assert_eq!(snapshot(&live)?, before);
    Ok(())
}

#[test]
fn should_prevalidate_target_without_retaining_unreachable_forward_authority()
-> Result<(), Box<dyn Error>> {
    // Given: a valid owner/input and structurally wrong target for its admitted MSE workload.
    let mut live = fixture(OptimizerVariant::AdamW32, false)?;
    let input = super::native_optimizer_test_support::binary32(2.0)?;
    let classes = crate::data_type::Tensor::new(
        vec![0_u32],
        kamerton_contracts::v1::TensorShape::new(&[1])?,
    )?;
    let before = snapshot(&live)?;
    // When: the composed operation refuses its target before creating a forward authority.
    let refused = super::super::evaluate_optimizer_gradients(
        &mut live.engine,
        &live.configuration,
        &input.view()?,
        &engine::GraphTarget::SoftmaxCrossEntropy(classes.view()?),
    );
    // Then: no inaccessible cache remains and a corrected evaluation can run on the same owner.
    assert!(refused.is_err());
    assert!(live.engine.activation_cache().is_none());
    assert_eq!(snapshot(&live)?, before);
    gradients(&mut live, 2.0, 0.5)?;
    Ok(())
}

#[test]
fn should_bind_exact_freeze_ordinals_instead_of_only_frozen_count() -> Result<(), Box<dyn Error>> {
    // Given: one complete authenticated source phase and two same-sized freeze selections.
    let mut live = fixture(OptimizerVariant::AdamW32, false)?;
    let gradient = gradients(&mut live, 2.0, 0.5)?;
    let plan =
        crate::configuration::ParameterShapePlan::new(live.configuration.model_configuration());
    let first = crate::optimizer::OptimizerFreezeSelection::new(&plan, &[0])?;
    let second = crate::optimizer::OptimizerFreezeSelection::new(&plan, &[1])?;
    let state =
        kamerton_host_optimizer::live_state_fingerprint("rust_educational", &live.optimizer);
    // When: the private phase derives both transaction identities from their exact authority.
    let first_generation = gradient.phase.next_generation(
        live.engine.parameter_registry(),
        &state,
        &live.initialization_record,
        &first,
    )?;
    let second_generation = gradient.phase.next_generation(
        live.engine.parameter_registry(),
        &state,
        &live.initialization_record,
        &second,
    )?;
    // Then: the actual ordinal set, not a receipt/count surrogate, changes the generation.
    assert_ne!(first_generation, second_generation);
    Ok(())
}

#[rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_bind_uint32_class_target_when_native_cross_entropy_is_evaluated(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a real initialized owner with an admitted one-class cross-entropy workload.
    let mut live = fixture(OptimizerVariant::AdamW32, bf16)?;
    let record = crate::configuration::ConfigurationRecord::new(
        *live.configuration.model_configuration(),
        live.configuration.optimizer_configuration().copied(),
        live.configuration.execution_configuration().clone(),
        Some(crate::configuration::WorkloadConfiguration::new(
            1,
            Some(crate::configuration::LossIdentity::SoftmaxCrossEntropy),
        )?),
    );
    let bytes = crate::configuration::serialize_configuration(&record)?;
    live.configuration = crate::configuration::AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &kamerton_cryptography::sha256_hex(&bytes),
    )?;
    let input = super::native_optimizer_test_support::binary32(2.0)?;
    let target = crate::data_type::Tensor::new(
        vec![0_u32],
        kamerton_contracts::v1::TensorShape::new(&[1])?,
    )?;
    let before = snapshot(&live)?;
    let frozen = freeze(&live, true)?;
    // When: original UINT32 target provenance accompanies real forward/backward and optimizer apply.
    let gradient = super::super::evaluate_optimizer_gradients(
        &mut live.engine,
        &live.configuration,
        &input.view()?,
        &engine::GraphTarget::SoftmaxCrossEntropy(target.view()?),
    )?;
    apply_native_optimizer(
        &mut live.engine,
        &mut live.optimizer,
        &live.configuration,
        &gradient,
        &frozen,
        &live.initialization_record,
    )?;
    // Then: exact one-class zero loss and unchanged parameter bytes still commit a fresh transaction.
    assert_eq!(
        gradient.result().loss().values()[0].to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(snapshot(&live)?.0.bytes(), before.0.bytes());
    assert_ne!(
        live.engine.parameter_generation_id(),
        before.0.artifact().parameter_generation_id().as_str()
    );
    Ok(())
}
