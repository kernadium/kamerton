use std::cell::Cell;
use std::error::Error;

use kamerton_contracts::v1::TensorShape;
use rstest::rstest;

use super::{
    OptimizerMomentKind, OptimizerMomentStorage, OptimizerMomentStorageKind,
    OptimizerParameterDescriptor, OptimizerParameterSource, OptimizerStateError,
    ParameterSourceError, create_state,
};
use crate::configuration::{
    ConfigurationError, OptimizerConfiguration, OptimizerVariant, ParameterShapePlan,
};
use crate::test_support::model_configuration;

const GENERATION_ZERO: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const GENERATION_ONE: &str = "1111111111111111111111111111111111111111111111111111111111111111";

#[derive(Clone, Copy)]
enum SourceFault {
    None,
    MissingParameter,
    ExtraParameter,
    WrongName,
    WrongShape,
    CountChanges,
    GenerationChanges,
    DescriptorUnavailable,
    CopyUnavailable,
    InvalidGeneration,
    NonFinite(f32),
    IncompleteBlock,
}

struct PlanParameterSource {
    descriptors: Vec<OptimizerParameterDescriptor>,
    expected_count: u64,
    fault: SourceFault,
    count_observations: Cell<u64>,
    generation_observations: Cell<u64>,
    copy_observations: Cell<u64>,
}

impl PlanParameterSource {
    fn new(plan: &ParameterShapePlan, fault: SourceFault) -> Result<Self, Box<dyn Error>> {
        let mut descriptors = Vec::new();
        for index in 0..plan.parameter_count() {
            let expected = plan.descriptor(index)?;
            descriptors.push(OptimizerParameterDescriptor::new(
                expected.canonical_name().to_owned(),
                expected.shape().clone(),
            ));
        }
        if matches!(fault, SourceFault::WrongName) {
            descriptors[0] = OptimizerParameterDescriptor::new(
                "foreign.weight".to_owned(),
                descriptors[0].shape().clone(),
            );
        }
        if matches!(fault, SourceFault::WrongShape) {
            descriptors[0] = OptimizerParameterDescriptor::new(
                descriptors[0].canonical_name().to_owned(),
                TensorShape::new(&[1])?,
            );
        }
        Ok(Self {
            descriptors,
            expected_count: plan.parameter_count(),
            fault,
            count_observations: Cell::new(0),
            generation_observations: Cell::new(0),
            copy_observations: Cell::new(0),
        })
    }

    fn copy_observations(&self) -> u64 {
        self.copy_observations.get()
    }

    fn total_observations(&self) -> u64 {
        self.count_observations.get()
            + self.generation_observations.get()
            + self.copy_observations.get()
    }
}

impl OptimizerParameterSource for PlanParameterSource {
    fn parameter_count(&self) -> Result<u64, ParameterSourceError> {
        let observation = self.count_observations.get();
        self.count_observations.set(observation + 1);
        let count = match self.fault {
            SourceFault::MissingParameter => self.expected_count - 1,
            SourceFault::ExtraParameter => self.expected_count + 1,
            SourceFault::CountChanges if observation != 0 => self.expected_count + 1,
            _ => self.expected_count,
        };
        Ok(count)
    }

    fn parameter_generation_id(&self) -> Result<String, ParameterSourceError> {
        let observation = self.generation_observations.get();
        self.generation_observations.set(observation + 1);
        let generation = match self.fault {
            SourceFault::GenerationChanges if observation != 0 => GENERATION_ONE,
            SourceFault::InvalidGeneration => "G",
            _ => GENERATION_ZERO,
        };
        Ok(generation.to_owned())
    }

    fn descriptor(&self, index: u64) -> Result<OptimizerParameterDescriptor, ParameterSourceError> {
        if matches!(self.fault, SourceFault::DescriptorUnavailable)
            && index + 1 == self.expected_count
        {
            return Err(ParameterSourceError::Unavailable);
        }
        let index = usize::try_from(index).map_err(|_| ParameterSourceError::Unavailable)?;
        self.descriptors
            .get(index)
            .cloned()
            .ok_or(ParameterSourceError::Unavailable)
    }

    fn copy_parameter_block(
        &self,
        parameter_index: u64,
        _element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), ParameterSourceError> {
        self.copy_observations.set(self.copy_observations.get() + 1);
        if matches!(self.fault, SourceFault::CopyUnavailable)
            && parameter_index + 1 == self.expected_count
        {
            return Err(ParameterSourceError::Unavailable);
        }
        match self.fault {
            SourceFault::NonFinite(value) => destination.fill(value),
            SourceFault::IncompleteBlock => {
                let complete_count = destination.len() - 1;
                destination[..complete_count].fill(0.0);
            }
            _ => destination.fill(0.0),
        }
        Ok(())
    }
}

fn optimizer_configuration(
    variant: OptimizerVariant,
) -> Result<OptimizerConfiguration, ConfigurationError> {
    OptimizerConfiguration::new(variant, 0.001, 0.9, 0.95, 1.0e-8, 0.1)
}

fn require_binary32(storage: &OptimizerMomentStorage) -> Result<&[f32], OptimizerStateError> {
    storage
        .binary32_values()
        .ok_or(OptimizerStateError::ParameterPlanMismatch)
}

fn assert_positive_zero(values: &[f32]) {
    assert!(values.iter().all(|value| value.to_bits() == 0));
}

#[test]
fn should_publish_complete_positive_zero_moments_when_adamw32_state_is_created()
-> Result<(), Box<dyn Error>> {
    // Given: an asymmetric one-block plan and one authenticated parameter generation.
    let model = model_configuration(2, 3, 1, 1, 1, false)?;
    let plan = ParameterShapePlan::new(&model);
    let source = PlanParameterSource::new(&plan, SourceFault::None)?;
    let configuration = optimizer_configuration(OptimizerVariant::AdamW32)?;

    // When: fresh AdamW32 state is constructed through the optimizer-owned source port.
    let state = create_state(&configuration, &plan, &source)?;

    // Then: every distinct moment is exact +0 and the generation and fresh ages are complete.
    assert_eq!(state.optimizer_variant(), OptimizerVariant::AdamW32);
    assert_eq!(state.parameter_generation_id(), GENERATION_ZERO);
    assert_eq!(state.parameter_states().len(), 7);
    for parameter in state.parameter_states() {
        let first = require_binary32(parameter.first_moment())?;
        let second = require_binary32(parameter.second_moment())?;
        assert_eq!(first.len(), parameter.shape().element_count() as usize);
        assert_eq!(second.len(), first.len());
        assert!(!std::ptr::eq(first, second));
        assert_positive_zero(first);
        assert_positive_zero(second);
    }
    assert_eq!(state.cohort_ages().first_beta_product(), [1.0; 11]);
    assert_eq!(state.cohort_ages().second_beta_product(), [1.0; 11]);
    assert_eq!(state.cohort_ages().update_count(), 0);
    Ok(())
}

#[test]
fn should_use_role_eligible_q8_zero_codes_when_hybrid_state_is_created()
-> Result<(), Box<dyn Error>> {
    // Given: five 4096-element matrices and 4096-element rank-one normalization scales.
    let model = model_configuration(1, 4096, 1, 1, 1, false)?;
    let plan = ParameterShapePlan::new(&model);
    let source = PlanParameterSource::new(&plan, SourceFault::None)?;
    let configuration = optimizer_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;

    // When: fresh hybrid state derives each representation from authenticated plan metadata.
    let state = create_state(&configuration, &plan, &source)?;

    // Then: only matrices use q8, with kind-specific zero codes and exact +0 scales.
    for (index, parameter) in state.parameter_states().iter().enumerate() {
        let uses_q8 = [0, 2, 3, 4, 6].contains(&index);
        let expected_kind = if uses_q8 {
            OptimizerMomentStorageKind::BlockwiseQ8
        } else {
            OptimizerMomentStorageKind::Binary32
        };
        assert_eq!(parameter.first_moment().storage_kind(), expected_kind);
        assert_eq!(parameter.second_moment().storage_kind(), expected_kind);
        if uses_q8 {
            assert_q8_fresh(parameter.first_moment(), OptimizerMomentKind::First, 127)?;
            assert_q8_fresh(parameter.second_moment(), OptimizerMomentKind::Second, 0)?;
        } else {
            assert_positive_zero(require_binary32(parameter.first_moment())?);
            assert_positive_zero(require_binary32(parameter.second_moment())?);
        }
    }
    Ok(())
}

fn assert_q8_fresh(
    storage: &OptimizerMomentStorage,
    expected_kind: OptimizerMomentKind,
    expected_code: u8,
) -> Result<(), OptimizerStateError> {
    let codes = storage
        .blockwise_q8_codes()
        .ok_or(OptimizerStateError::ParameterPlanMismatch)?;
    let scales = storage
        .blockwise_q8_scales()
        .ok_or(OptimizerStateError::ParameterPlanMismatch)?;
    assert_eq!(storage.blockwise_q8_moment_kind(), Some(expected_kind));
    assert!(codes.iter().all(|code| *code == expected_code));
    assert_positive_zero(scales);
    Ok(())
}

#[test]
fn should_allocate_partial_final_q8_block_when_matrix_has_4097_elements()
-> Result<(), Box<dyn Error>> {
    // Given: one eligible input matrix with 4097 tensor-local row-major elements.
    let model = model_configuration(241, 17, 1, 1, 1, false)?;
    let plan = ParameterShapePlan::new(&model);
    let source = PlanParameterSource::new(&plan, SourceFault::None)?;
    let configuration = optimizer_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;

    // When: the hybrid state's first parameter moments are materialized.
    let state = create_state(&configuration, &plan, &source)?;

    // Then: each moment owns 4097 codes and ceil(4097 / 256) = 17 scales.
    let first = state.parameter_states()[0].first_moment();
    let second = state.parameter_states()[0].second_moment();
    assert_eq!(first.blockwise_q8_codes().map(<[u8]>::len), Some(4097));
    assert_eq!(second.blockwise_q8_codes().map(<[u8]>::len), Some(4097));
    assert_eq!(first.blockwise_q8_scales().map(<[f32]>::len), Some(17));
    assert_eq!(second.blockwise_q8_scales().map(<[f32]>::len), Some(17));
    for parameter in &state.parameter_states()[1..] {
        assert_eq!(
            parameter.first_moment().storage_kind(),
            OptimizerMomentStorageKind::Binary32
        );
        assert_eq!(
            parameter.second_moment().storage_kind(),
            OptimizerMomentStorageKind::Binary32
        );
    }
    Ok(())
}

#[test]
fn should_keep_cohort_count_invariant_when_output_bias_is_present() -> Result<(), Box<dyn Error>> {
    // Given: otherwise identical plans with and without the optional output bias.
    let biasless_model = model_configuration(2, 3, 1, 1, 1, false)?;
    let biased_model = model_configuration(2, 3, 1, 1, 1, true)?;
    let biasless_plan = ParameterShapePlan::new(&biasless_model);
    let biased_plan = ParameterShapePlan::new(&biased_model);
    let biasless_source = PlanParameterSource::new(&biasless_plan, SourceFault::None)?;
    let biased_source = PlanParameterSource::new(&biased_plan, SourceFault::None)?;
    let configuration = optimizer_configuration(OptimizerVariant::AdamW32)?;

    // When: both complete states are created.
    let biasless = create_state(&configuration, &biasless_plan, &biasless_source)?;
    let biased = create_state(&configuration, &biased_plan, &biased_source)?;

    // Then: the bias adds one payload entry but no new update cohort.
    assert_eq!(biasless.parameter_states().len(), 7);
    assert_eq!(biased.parameter_states().len(), 8);
    assert_eq!(biasless.cohort_ages().first_beta_product().len(), 11);
    assert_eq!(biased.cohort_ages().first_beta_product().len(), 11);
    assert_eq!(
        biased.parameter_states()[7].canonical_name(),
        "output_projection.bias"
    );
    Ok(())
}

#[rstest]
#[case::missing_parameter(
    SourceFault::MissingParameter,
    OptimizerStateError::ParameterPlanMismatch
)]
#[case::extra_parameter(
    SourceFault::ExtraParameter,
    OptimizerStateError::ParameterPlanMismatch
)]
#[case::wrong_name(SourceFault::WrongName, OptimizerStateError::ParameterPlanMismatch)]
#[case::wrong_shape(SourceFault::WrongShape, OptimizerStateError::ParameterPlanMismatch)]
#[case::count_changes(SourceFault::CountChanges, OptimizerStateError::ParameterSourceChanged)]
#[case::generation_changes(
    SourceFault::GenerationChanges,
    OptimizerStateError::ParameterSourceChanged
)]
#[case::descriptor_unavailable(
    SourceFault::DescriptorUnavailable,
    OptimizerStateError::ParameterSource(ParameterSourceError::Unavailable)
)]
#[case::copy_unavailable(
    SourceFault::CopyUnavailable,
    OptimizerStateError::ParameterSource(ParameterSourceError::Unavailable)
)]
fn should_leave_publication_empty_when_parameter_source_is_malformed(
    #[case] fault: SourceFault,
    #[case] expected_error: OptimizerStateError,
) -> Result<(), Box<dyn Error>> {
    // Given: a malformed or unstable source and an empty caller-owned publication slot.
    let model = model_configuration(2, 3, 1, 1, 1, false)?;
    let plan = ParameterShapePlan::new(&model);
    let source = PlanParameterSource::new(&plan, fault)?;
    let configuration = optimizer_configuration(OptimizerVariant::AdamW32)?;
    let mut published = None;

    // When: the complete create-state transaction is attempted.
    let observed_error = match create_state(&configuration, &plan, &source) {
        Ok(state) => {
            published = Some(state);
            None
        }
        Err(error) => Some(error),
    };

    // Then: the exact refusal is returned and no partial state becomes observable.
    assert_eq!(observed_error, Some(expected_error));
    assert!(published.is_none());
    Ok(())
}

#[rstest]
#[case::nan(SourceFault::NonFinite(f32::NAN))]
#[case::positive_infinity(SourceFault::NonFinite(f32::INFINITY))]
#[case::negative_infinity(SourceFault::NonFinite(f32::NEG_INFINITY))]
#[case::incomplete_block(SourceFault::IncompleteBlock)]
fn should_refuse_source_when_parameter_block_is_not_completely_finite(
    #[case] fault: SourceFault,
) -> Result<(), Box<dyn Error>> {
    // Given: a source whose first requested block is nonfinite or incompletely written.
    let model = model_configuration(2, 3, 1, 1, 1, false)?;
    let plan = ParameterShapePlan::new(&model);
    let source = PlanParameterSource::new(&plan, fault)?;
    let configuration = optimizer_configuration(OptimizerVariant::AdamW32)?;

    // When: source authentication streams the parameter values.
    let observed = create_state(&configuration, &plan, &source);

    // Then: finite validation refuses before publishing state.
    assert_eq!(
        observed.err(),
        Some(OptimizerStateError::NonFiniteParameterValue)
    );
    assert_eq!(source.copy_observations(), 1);
    Ok(())
}

#[test]
fn should_refuse_generation_before_values_when_identity_is_not_lowercase_sha256()
-> Result<(), Box<dyn Error>> {
    // Given: a source with a malformed generation identity.
    let model = model_configuration(2, 3, 1, 1, 1, false)?;
    let plan = ParameterShapePlan::new(&model);
    let source = PlanParameterSource::new(&plan, SourceFault::InvalidGeneration)?;
    let configuration = optimizer_configuration(OptimizerVariant::AdamW32)?;

    // When: create-state authentication observes the initial identity.
    let observed = create_state(&configuration, &plan, &source);

    // Then: the identity is refused before any parameter value is copied.
    assert_eq!(
        observed.err(),
        Some(OptimizerStateError::InvalidParameterGenerationId)
    );
    assert_eq!(source.copy_observations(), 0);
    Ok(())
}

#[test]
fn should_refuse_unrepresentable_state_before_parameter_source_is_observed()
-> Result<(), Box<dyn Error>> {
    // Given: a valid plan containing a moment tensor larger than the target allocation domain.
    let model = model_configuration(1_600_000_000, 1_500_000_000, 1, 1, 1, false)?;
    let plan = ParameterShapePlan::new(&model);
    let source = PlanParameterSource::new(&plan, SourceFault::None)?;
    let configuration = optimizer_configuration(OptimizerVariant::AdamW32)?;

    // When: create-state preflights every required allocation.
    let observed = create_state(&configuration, &plan, &source);

    // Then: target extent refusal occurs before any source observation or candidate publication.
    assert_eq!(
        observed.err(),
        Some(OptimizerStateError::ExtentUnrepresentable)
    );
    assert_eq!(source.total_observations(), 0);
    Ok(())
}
