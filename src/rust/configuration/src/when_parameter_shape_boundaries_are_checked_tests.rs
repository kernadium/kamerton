//! Behavior tests for checked configuration-owned parameter-plan boundaries.

use std::error::Error;

use super::{GraphParameterRole, ModelConfiguration, ModelConfigurationValues, ParameterShapePlan};

fn model(width: i32, blocks: i32) -> Result<ModelConfiguration, super::ConfigurationError> {
    ModelConfiguration::new(ModelConfigurationValues {
        input_width: 1,
        model_width: width,
        intermediate_width: 1,
        block_count: blocks,
        output_width: 1,
        output_bias: false,
        rms_epsilon: 1.0e-6,
    })
}

#[test]
fn should_pin_maximum_matrix_ordinals_when_full_plan_is_not_materialized()
-> Result<(), Box<dyn Error>> {
    // Given: the maximum admitted block count and an O(1)-memory plan.
    let configuration = model(1, 100_000_000)?;
    let plan = ParameterShapePlan::new(&configuration);

    // When: final block-down and output matrix descriptors are addressed directly.
    let final_down = plan.matrix_descriptor(300_000_000)?;
    let output = plan.matrix_descriptor(300_000_001)?;

    // Then: exact eight-digit naming and terminal ordinals remain within PRNG-001.
    assert_eq!(plan.parameter_count(), 400_000_003);
    assert_eq!(plan.matrix_count(), 300_000_002);
    assert_eq!(
        final_down.canonical_name(),
        "blocks.99999999.down_projection.weight"
    );
    assert_eq!(
        final_down.graph_role(),
        GraphParameterRole::BlockDownProjectionWeight
    );
    assert_eq!(plan.matrix_ordinal(&final_down), Ok(300_000_000));
    assert_eq!(output.canonical_name(), "output_projection.weight");
    assert_eq!(plan.matrix_ordinal(&output), Ok(300_000_001));
    Ok(())
}

#[test]
fn should_refuse_constant_and_foreign_descriptor_when_ordinal_is_requested()
-> Result<(), Box<dyn Error>> {
    // Given: one plan, one of its constants, and a differently shaped foreign matrix.
    let configuration = model(1, 1)?;
    let foreign_configuration = model(2, 1)?;
    let plan = ParameterShapePlan::new(&configuration);
    let constant = plan.descriptor(1)?;
    let foreign = ParameterShapePlan::new(&foreign_configuration).matrix_descriptor(0)?;

    // When: matrix ordinals are requested for both invalid descriptors.
    let constant_result = plan.matrix_ordinal(&constant);
    let foreign_result = plan.matrix_ordinal(&foreign);

    // Then: neither descriptor can cross the configuration-owned boundary.
    assert!(constant_result.is_err());
    assert!(foreign_result.is_err());
    assert!(plan.descriptor(plan.parameter_count()).is_err());
    assert!(plan.matrix_descriptor(plan.matrix_count()).is_err());
    Ok(())
}
