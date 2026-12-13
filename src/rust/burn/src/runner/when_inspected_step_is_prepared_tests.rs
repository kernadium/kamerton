//! Equivalence and prevalidation checks for Burn's inspected training-step preparation boundary.

use std::error::Error;

use kamerton_configuration::{
    LossIdentity, ModelConfiguration, ModelConfigurationValues, OptimizerVariant,
};

use super::when_cpu_training_is_executed_tests::{
    PreparedCpuTrainingFixture, prepare_cpu_training_fixture,
};
use crate::engine::{BurnGraphTarget, dump_state};
use crate::optimizer::OptimizerFreezeSelection;
use crate::runner::{BurnTrainingError, dump_optimizer_state};

#[test]
fn should_match_resident_training_step_and_capture_gradients_when_inspected_step_runs()
-> Result<(), Box<dyn Error>> {
    // Given: two identical CPU Flex training states and one shared partial freeze selection.
    let PreparedCpuTrainingFixture {
        state: mut resident_state,
        input_shape,
        input,
        target_shape,
        target_values,
    } = prepare_cpu_training_fixture("fp32", OptimizerVariant::AdamW32)?;
    let mut inspected_state =
        prepare_cpu_training_fixture("fp32", OptimizerVariant::AdamW32)?.state;
    assert_eq!(
        resident_state
            .configuration()
            .workload_configuration()
            .and_then(|workload| workload.loss_identity()),
        Some(LossIdentity::MeanSquaredError)
    );
    let target = BurnGraphTarget::MeanSquaredError {
        shape: &target_shape,
        values: &target_values,
    };
    let freeze = OptimizerFreezeSelection::new(
        resident_state.configuration().model_configuration(),
        &[0],
        &"a".repeat(64),
    )?;
    // When: one state runs resident preparation and the peer runs inspected preparation.
    let resident_prediction = resident_state.forward(&input_shape, &input, "inspected-parity")?;
    let resident_candidate = resident_state.prepare_training_step_with_freeze(
        &resident_prediction,
        &target,
        "inspected-parity",
        &freeze,
    )?;
    let inspected_prediction = inspected_state.forward(&input_shape, &input, "inspected-parity")?;
    let (backward_result, inspected_candidate) = inspected_state.prepare_inspected_training_step(
        &inspected_prediction,
        &target,
        "inspected-parity",
        &freeze,
    )?;
    // Then: scalar loss, gradient inventory, and adopted parameter/optimizer bytes match bitwise.
    assert_eq!(
        inspected_candidate.loss().to_bits(),
        resident_candidate.loss().to_bits()
    );
    assert_eq!(
        backward_result.loss().to_bits(),
        resident_candidate.loss().to_bits()
    );
    assert_eq!(
        backward_result.gradient_registry().len(),
        inspected_state.engine().parameter_registry().len()
    );
    assert!(
        backward_result
            .gradient_registry()
            .entries()
            .iter()
            .all(|entry| entry.values().iter().all(|value| value.is_finite()))
    );
    resident_state.adopt_training_step(resident_candidate)?;
    inspected_state.adopt_training_step(inspected_candidate)?;
    assert_eq!(
        dump_state(inspected_state.engine())?,
        dump_state(resident_state.engine())?
    );
    assert_eq!(
        dump_optimizer_state(&inspected_state)?,
        dump_optimizer_state(&resident_state)?
    );
    Ok(())
}

#[test]
fn should_preserve_forward_tape_when_inspected_step_refuses_foreign_freeze_selection()
-> Result<(), Box<dyn Error>> {
    // Given: one live forward prediction and a freeze selection bound to a different model shape.
    let PreparedCpuTrainingFixture {
        mut state,
        input_shape,
        input,
        target_shape,
        target_values,
    } = prepare_cpu_training_fixture("fp32", OptimizerVariant::AdamW32)?;
    let foreign_model = ModelConfiguration::new(ModelConfigurationValues {
        input_width: 3,
        model_width: 5,
        intermediate_width: 7,
        block_count: 2,
        output_width: 4,
        output_bias: true,
        rms_epsilon: 1e-5,
    })?;
    let foreign_freeze = OptimizerFreezeSelection::new(&foreign_model, &[0], &"b".repeat(64))?;
    let valid_freeze = OptimizerFreezeSelection::new(
        state.configuration().model_configuration(),
        &[],
        &"c".repeat(64),
    )?;
    let target = BurnGraphTarget::MeanSquaredError {
        shape: &target_shape,
        values: &target_values,
    };
    let prediction = state.forward(&input_shape, &input, "foreign-freeze")?;
    // When: inspected preparation refuses the foreign freeze selection before reverse execution.
    let refused = state.prepare_inspected_training_step(
        &prediction,
        &target,
        "foreign-freeze",
        &foreign_freeze,
    );
    // Then: the refusal is typed and the same forward prediction remains usable for a valid step.
    assert!(matches!(
        refused,
        Err(BurnTrainingError::OptimizerStep { .. })
    ));
    let (_, candidate) = state.prepare_inspected_training_step(
        &prediction,
        &target,
        "foreign-freeze",
        &valid_freeze,
    )?;
    assert!(candidate.loss().is_finite());
    Ok(())
}
