//! Backend-free transaction tests for the rust_cubecl optimizer facade.

use std::cell::Cell;
use std::error::Error;

use kamerton_configuration::{
    ModelConfiguration, ModelConfigurationValues, OptimizerConfiguration, OptimizerVariant,
    ParameterShapePlan,
};

use super::{
    OptimizerMomentKind, OptimizerMomentStorageKind, OptimizerParameterDescriptor,
    OptimizerParameterSource, OptimizerParameterSourceError, OptimizerStateAllocationError,
    OptimizerStateAllocationPort, OptimizerStateError, OptimizerStateInitialValue,
    OptimizerStateTensorDescriptor, create_state,
};

const GENERATION: &str = "1111111111111111111111111111111111111111111111111111111111111111";

struct PlanSource {
    plan: ParameterShapePlan,
}

impl OptimizerParameterSource for PlanSource {
    fn parameter_count(&self) -> Result<u64, OptimizerParameterSourceError> {
        Ok(self.plan.parameter_count())
    }

    fn parameter_generation_id(&self) -> Result<String, OptimizerParameterSourceError> {
        Ok(GENERATION.to_owned())
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerParameterDescriptor, OptimizerParameterSourceError> {
        let descriptor = self
            .plan
            .descriptor(index)
            .map_err(|_error| OptimizerParameterSourceError::Unavailable)?;
        Ok(OptimizerParameterDescriptor::new(
            descriptor.canonical_name().to_owned(),
            descriptor.shape().clone(),
        ))
    }
}

struct RecordingAllocationPort {
    allocation_count: Cell<usize>,
    synchronization_count: Cell<usize>,
    fail_at: Option<usize>,
    fail_synchronization: bool,
}

impl OptimizerStateAllocationPort for RecordingAllocationPort {
    type Allocation = (String, OptimizerStateInitialValue);

    fn allocate(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        initial_value: OptimizerStateInitialValue,
    ) -> Result<Self::Allocation, OptimizerStateAllocationError> {
        let next = self.allocation_count.get() + 1;
        self.allocation_count.set(next);
        if self.fail_at == Some(next) {
            return Err(OptimizerStateAllocationError::Runtime {
                operation: "test allocation",
                detail: "injected refusal".to_owned(),
            });
        }
        Ok((descriptor.canonical_name().to_owned(), initial_value))
    }

    fn synchronize(&self) -> Result<(), OptimizerStateAllocationError> {
        self.synchronization_count
            .set(self.synchronization_count.get() + 1);
        if self.fail_synchronization {
            return Err(OptimizerStateAllocationError::Runtime {
                operation: "test synchronization",
                detail: "injected refusal".to_owned(),
            });
        }
        Ok(())
    }
}

#[test]
fn should_return_no_state_when_private_allocation_refuses() -> Result<(), Box<dyn Error>> {
    // Given: one eligible q8 matrix whose provider refuses the first moment's scale allocation.
    let model = model_configuration_with_widths(241, 17)?;
    let source = PlanSource {
        plan: ParameterShapePlan::new(&model),
    };
    let optimizer = optimizer_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;
    let port = RecordingAllocationPort {
        allocation_count: Cell::new(0),
        synchronization_count: Cell::new(0),
        fail_at: Some(2),
        fail_synchronization: false,
    };
    let mut published = None;

    // When: complete state construction encounters that provider refusal.
    let observed = match create_state(&optimizer, &model, &source, &port) {
        Ok(state) => {
            published = Some(state);
            None
        }
        Err(error) => Some(error),
    };

    // Then: no state or synchronization becomes observable after the partial private candidate.
    assert!(matches!(observed, Some(OptimizerStateError::Allocation(_))));
    assert!(published.is_none());
    assert_eq!(port.allocation_count.get(), 2);
    assert_eq!(port.synchronization_count.get(), 0);
    Ok(())
}

#[test]
fn should_return_no_state_when_complete_candidate_cannot_synchronize() -> Result<(), Box<dyn Error>>
{
    // Given: a provider that allocates the complete private candidate but refuses synchronization.
    let model = model_configuration()?;
    let source = PlanSource {
        plan: ParameterShapePlan::new(&model),
    };
    let optimizer = optimizer_configuration(OptimizerVariant::AdamW32)?;
    let port = RecordingAllocationPort {
        allocation_count: Cell::new(0),
        synchronization_count: Cell::new(0),
        fail_at: None,
        fail_synchronization: true,
    };
    let mut published = None;

    // When: the final provider boundary refuses before the complete state is returned.
    let observed = match create_state(&optimizer, &model, &source, &port) {
        Ok(state) => {
            published = Some(state);
            None
        }
        Err(error) => Some(error),
    };

    // Then: all seventeen private tensors are dropped and no state is published.
    assert!(matches!(observed, Some(OptimizerStateError::Allocation(_))));
    assert!(published.is_none());
    assert_eq!(port.allocation_count.get(), 17);
    assert_eq!(port.synchronization_count.get(), 1);
    Ok(())
}

#[test]
fn should_describe_partial_final_block_when_hybrid_matrix_has_4097_elements()
-> Result<(), Box<dyn Error>> {
    // Given: exactly one eligible 17-by-241 matrix with a tensor-local partial final block.
    let model = model_configuration_with_widths(241, 17)?;
    let source = PlanSource {
        plan: ParameterShapePlan::new(&model),
    };
    let optimizer = optimizer_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;
    let port = RecordingAllocationPort {
        allocation_count: Cell::new(0),
        synchronization_count: Cell::new(0),
        fail_at: None,
        fail_synchronization: false,
    };

    // When: the backend-neutral transaction constructs the complete hybrid state.
    let state = create_state(&optimizer, &model, &source, &port)?;

    // Then: exact code/scale shapes, roles, names, and fresh values bind the first matrix.
    let first_parameter = &state.parameter_states()[0];
    for (moment, kind, suffix, initial_code) in [
        (
            first_parameter.first_moment(),
            OptimizerMomentKind::First,
            "first_moment",
            OptimizerStateInitialValue::FirstMomentPositiveZeroCode,
        ),
        (
            first_parameter.second_moment(),
            OptimizerMomentKind::Second,
            "second_moment",
            OptimizerStateInitialValue::SecondMomentZeroCode,
        ),
    ] {
        assert_eq!(
            moment.storage_kind(),
            OptimizerMomentStorageKind::BlockwiseQ8
        );
        let q8 = moment
            .blockwise_q8()
            .ok_or(OptimizerStateError::ParameterPlanMismatch)?;
        assert_eq!(q8.moment_kind(), kind);
        assert_eq!(q8.block_size(), 256);
        assert_eq!(
            q8.moment_code().descriptor().shape().dimensions(),
            [17, 241]
        );
        assert_eq!(q8.moment_scale().descriptor().shape().dimensions(), [17]);
        assert_eq!(
            q8.moment_code().descriptor().canonical_name(),
            format!("input_projection.weight.{suffix}.moment_code")
        );
        assert_eq!(q8.moment_code().allocation().1, initial_code);
        assert_eq!(
            q8.moment_scale().allocation().1,
            OptimizerStateInitialValue::PositiveZeroBinary32
        );
    }
    assert_eq!(port.allocation_count.get(), 19);
    assert_eq!(port.synchronization_count.get(), 1);
    Ok(())
}

#[test]
fn should_apply_q8_threshold_only_to_matrix_weights() -> Result<(), Box<dyn Error>> {
    for (model_width, expected_matrix_kind) in [
        (4095, OptimizerMomentStorageKind::Binary32),
        (4096, OptimizerMomentStorageKind::BlockwiseQ8),
    ] {
        // Given: a matrix and rank-one normalization scale at the same threshold boundary.
        let model = model_configuration_with_widths(1, model_width)?;
        let source = PlanSource {
            plan: ParameterShapePlan::new(&model),
        };
        let optimizer = optimizer_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;
        let port = RecordingAllocationPort {
            allocation_count: Cell::new(0),
            synchronization_count: Cell::new(0),
            fail_at: None,
            fail_synchronization: false,
        };

        // When: exact role and element count derive the fresh storage representation.
        let state = create_state(&optimizer, &model, &source, &port)?;

        // Then: the matrix crosses at 4096 while the equally long rank-one scale stays fp32.
        assert_eq!(
            state.parameter_states()[0].first_moment().storage_kind(),
            expected_matrix_kind
        );
        assert_eq!(
            state.parameter_states()[1].first_moment().storage_kind(),
            OptimizerMomentStorageKind::Binary32
        );
    }
    Ok(())
}

fn model_configuration() -> Result<ModelConfiguration, Box<dyn Error>> {
    model_configuration_with_widths(2, 3)
}

fn model_configuration_with_widths(
    input_width: i32,
    model_width: i32,
) -> Result<ModelConfiguration, Box<dyn Error>> {
    Ok(ModelConfiguration::new(ModelConfigurationValues {
        input_width,
        model_width,
        intermediate_width: 1,
        block_count: 1,
        output_width: 1,
        output_bias: false,
        rms_epsilon: 1.0e-5,
    })?)
}

fn optimizer_configuration(
    variant: OptimizerVariant,
) -> Result<OptimizerConfiguration, Box<dyn Error>> {
    Ok(OptimizerConfiguration::new(
        variant, 0.001, 0.9, 0.95, 1.0e-8, 0.1,
    )?)
}
