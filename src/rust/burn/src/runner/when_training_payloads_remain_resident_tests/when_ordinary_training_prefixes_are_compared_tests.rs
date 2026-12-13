//! Independent M=2/N=4 initial owners with the same ordered input/target prefix.

use super::*;

#[rstest::rstest]
fn should_preserve_loss_and_checkpoint_prefixes_when_ordinary_training_runs_longer(
    #[values("bf16", "fp32")] dtype: &str,
    #[values(OptimizerVariant::AdamW32, OptimizerVariant::HybridBlockwiseAdamW8Bit)]
    variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: independently initialized ordinary resident states, with no prefix sharing/reset.
    let mut short = owner(configuration(variant, "mean_squared_error")?, Some(dtype))?;
    let mut long = owner(configuration(variant, "mean_squared_error")?, Some(dtype))?;
    let initial = dump_state(long.engine())?;
    assert_eq!(dump_state(short.engine())?, initial);
    let mut short_losses = Vec::new();
    let mut long_losses = Vec::new();
    let mut prefix = None;
    // When: the same ordinary resident loop executes M and N requested updates.
    let step_uploads = expected_step_uploads(&long);
    let initial_codebooks = one_time_codebook_uploads(variant);
    for ordinal in 0..4 {
        take();
        long_losses.push(step(&mut long, ordinal, &[], true)?.to_bits());
        assert_eq!(
            take(),
            Counts {
                scalar_losses: 1,
                host_uploads: step_uploads + if ordinal == 0 { initial_codebooks } else { 0 },
                ..Counts::default()
            }
        );
        assert_eq!(
            long.optimizer_state().cohort_ages().update_count_value(),
            ordinal as u64 + 1
        );
        if ordinal == 1 {
            prefix = Some((dump_state(long.engine())?, dump_optimizer_state(&long)?));
        }
    }
    for ordinal in 0..2 {
        short_losses.push(step(&mut short, ordinal, &[], true)?.to_bits());
    }
    // Then: every shared-prefix loss and both complete states match; later updates stay live.
    assert_eq!(short_losses, long_losses[..2]);
    assert_eq!(
        prefix.ok_or("prefix absent")?,
        (dump_state(short.engine())?, dump_optimizer_state(&short)?,)
    );
    assert_ne!(dump_state(long.engine())?, initial);
    assert_ne!(dump_state(long.engine())?, dump_state(short.engine())?);
    assert!(long.activation_cache().is_none());
    Ok(())
}
