//! Native freeze value/model/transaction controls without allocating any device state.

use super::derive_generation;
use crate::optimizer::{
    OptimizerCohortBroadcast, OptimizerFreezeSelection, OptimizerGradientDescriptor,
    OptimizerGradientSource, OptimizerGradientSourceError, cohort_slice,
};
use kamerton_configuration::{ModelConfiguration, ModelConfigurationValues, ParameterShapePlan};
use std::error::Error;

fn model(input_width: i32) -> Result<ModelConfiguration, Box<dyn Error>> {
    Ok(ModelConfiguration::new(ModelConfigurationValues {
        input_width,
        model_width: 16,
        intermediate_width: 256,
        block_count: 1,
        output_width: 2,
        output_bias: false,
        rms_epsilon: 1.0e-6,
    })?)
}

struct Metadata;
impl OptimizerGradientSource for Metadata {
    fn configuration_sha256(&self) -> &str {
        "configuration"
    }
    fn batch_identity(&self) -> &str {
        "batch"
    }
    fn source_parameter_generation_id(&self) -> &str {
        "generation"
    }
    fn gradient_count(&self) -> u64 {
        0
    }
    fn descriptor(
        &self,
        _: u64,
    ) -> Result<OptimizerGradientDescriptor, OptimizerGradientSourceError> {
        Err(OptimizerGradientSourceError::IndexOutOfRange)
    }
}

#[test]
fn should_bind_the_exact_freeze_artifact_and_complete_selection_into_next_generation()
-> Result<(), Box<dyn Error>> {
    // Given: explicit metadata fixture; this tests framing, not gradient admission or execution.
    let model = model(16)?;
    let empty = OptimizerFreezeSelection::new(&model, &[], &"a".repeat(64))?;
    let changed_artifact = OptimizerFreezeSelection::new(&model, &[], &"b".repeat(64))?;
    let selected = OptimizerFreezeSelection::new(&model, &[32], &"a".repeat(64))?;
    let derive =
        |selection| derive_generation("config", "parameters", &Metadata, "state", 13, selection);
    // When: derive generations for each distinct freeze authority.
    let identities = [
        derive(None)?,
        derive(Some(&empty))?,
        derive(Some(&changed_artifact))?,
        derive(Some(&selected))?,
    ];
    // Then: all-active, explicit empty, changed bytes and changed ordinals differ.
    for (index, left) in identities.iter().enumerate() {
        for right in identities.iter().skip(index + 1) {
            assert_ne!(left, right);
        }
    }
    assert_eq!(derive(Some(&selected))?, identities[3]);
    Ok(())
}

#[rstest::rstest]
#[case::out_of_range(&[306])]
#[case::duplicate(&[32,32])]
#[case::unsorted(&[32,0])]
fn should_require_sorted_complete_cohorts_and_the_exact_model(
    #[case] ordinals: &[u64],
) -> Result<(), Box<dyn Error>> {
    // Given: the complete count is 306 and model changes can preserve that count.
    let model = model(16)?;
    let selected = OptimizerFreezeSelection::new(&model, &[0, 32, 305], &"a".repeat(64))?;
    // When: admit each invalid ordinal selection without binding a device.
    let observed = OptimizerFreezeSelection::new(&model, ordinals, &"a".repeat(64));
    // Then: range and order violations refuse.
    assert!(observed.is_err());
    assert!(OptimizerFreezeSelection::new(&model, &[], "not-sha").is_err());
    let other = ModelConfiguration::new(ModelConfigurationValues {
        input_width: 32,
        model_width: 16,
        intermediate_width: 256,
        block_count: 1,
        output_width: 2,
        output_bias: false,
        rms_epsilon: 1.0e-6,
    })?;
    assert!(selected.require_model(&other).is_err());
    let mask = selected.active_mask()?;
    assert_eq!(mask.len(), 306);
    assert_eq!(mask.iter().filter(|&&active| active == 0).count(), 3);
    assert_eq!((mask[0], mask[32], mask[305]), (0, 0, 0));
    Ok(())
}

#[rstest::rstest]
#[case::up(2, OptimizerCohortBroadcast::Rows)]
#[case::gate(3, OptimizerCohortBroadcast::Rows)]
#[case::down(4, OptimizerCohortBroadcast::Columns)]
fn should_map_up_gate_rows_and_down_columns_to_the_same_intermediate_cohort(
    #[case] ordinal: u64,
    #[case] broadcast: OptimizerCohortBroadcast,
) -> Result<(), Box<dyn Error>> {
    // Given: the three gated-intermediate parameter roles in canonical parameter order.
    let model = model(16)?;
    let plan = ParameterShapePlan::new(&model);
    // When: map each gated parameter descriptor to its cohort slice.
    let slice = cohort_slice(&model, &plan.descriptor(ordinal)?)?;
    // Then: shared ordinals select whole rows or columns, never partial cohorts.
    assert_eq!(
        (slice.start(), slice.count(), slice.broadcast()),
        (32, 256, broadcast)
    );
    Ok(())
}
