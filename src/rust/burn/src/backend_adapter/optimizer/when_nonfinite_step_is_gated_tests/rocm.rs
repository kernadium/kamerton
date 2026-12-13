//! Physical ROCm execution of the same candidate-allocation keep assertions.

use super::*;

#[rstest::rstest]
#[case::nan(f32::NAN, false)]
#[case::infinity(f32::INFINITY, false)]
#[case::produced_overflow(f32::MAX, false)]
#[case::nonfinite_loss(0.0, true)]
fn should_keep_actual_candidate_and_live_state_when_rocm_step_value_is_nonfinite(
    #[case] fault: f32,
    #[case] failed_loss: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: the production ROCm BF16 offer and both existing optimizer variants.
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        let configuration = crate::test_support::training_configuration(variant)?;
        let engine = crate::engine::initialize_rocm_unregistered(
            &configuration,
            &crate::test_support::initialization_input(0x123)?,
            0,
        )?;
        // When: actual arithmetic, private candidate masks and completion execute on ROCm.
        let error =
            detected_step_failure_on_engine(&configuration, engine, fault, failed_loss, variant)?;
        // Then: every recorded parameter/moment/q8 code/scale/count is kept exactly.
        assert_eq!(error, OptimizerStepError::NonFiniteStepValue);
    }
    Ok(())
}

#[test]
fn should_keep_u8_and_u64_allocations_when_rocm_late_status_fails()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the physical backend, not a CPU result relabelled as device evidence.
    let configuration = crate::test_support::training_configuration(OptimizerVariant::AdamW32)?;
    let engine = crate::engine::initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    // When: the unchanged keep helper reads the actual ROCm masked allocations.
    // Then: its float/U8/U64 assertions require every original allocation to survive.
    check_allocation_keep(engine)
}
