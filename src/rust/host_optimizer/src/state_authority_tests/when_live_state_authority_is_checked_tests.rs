//! Parity tests verifying `require_live_state_authority` and `require_live_state` enforce
//! identical header, inventory, persisted-descriptor, and lineage refusals.

use std::error::Error;

use kamerton_contracts::v1::TensorShape;
use rstest::rstest;

use crate::configuration::{OptimizerVariant, ParameterShapePlan};

use super::persistence_test_support::{
    GENERATION_ONE, GENERATION_ZERO, INITIALIZATION_SHA256, StableParameterSource,
    admitted_configuration, candidate, descriptor, initialization_record, optimizer_configuration,
};
use super::{
    NeuronResetGenerationLedger, OptimizerMomentStorage, OptimizerParameterDescriptor,
    OptimizerParameterMomentState, OptimizerState, OptimizerStateAndLedger, OptimizerStateArtifact,
    OptimizerStateBindings, OptimizerStateCodecError, OptimizerStateError, UpdateCohortAgeState,
    dump_state, require_live_state, require_live_state_authority,
};

#[derive(Clone, Copy)]
enum StateInventoryFault {
    Truncated,
    SwappedDescriptors,
}

#[derive(Clone, Copy)]
enum HeaderFault {
    VariantMismatch,
    SourceInvalidGeneration,
    StateGenerationMismatch,
    SourceCountMismatch,
    SourceDescriptorNameMismatch,
    SourceDescriptorShapeMismatch,
    StateInventoryCountMismatch,
    StateDescriptorMismatch,
}

#[derive(Clone, Copy)]
enum DescriptorFault {
    PersistedGeneration,
    PersistedVariant,
    InitializationLineage,
}

type ValidationPair = (
    Result<(), OptimizerStateCodecError>,
    Result<(), OptimizerStateCodecError>,
);

fn tiny_plan() -> Result<ParameterShapePlan, Box<dyn Error>> {
    let model = crate::test_support::model_configuration(4, 4, 8, 1, 2, true)?;
    Ok(ParameterShapePlan::new(&model))
}

fn evaluate_both_validators(
    plan: &ParameterShapePlan,
    binding_variant: OptimizerVariant,
    source: &StableParameterSource,
    live: &OptimizerStateAndLedger,
) -> Result<ValidationPair, Box<dyn Error>> {
    let admitted = admitted_configuration(plan, optimizer_configuration(binding_variant)?)?;
    let bindings = OptimizerStateBindings::new(plan, &admitted, source)?;
    let init = initialization_record(plan)?;
    Ok((
        require_live_state_authority(&bindings, live, &init),
        require_live_state(&bindings, live, &init),
    ))
}

fn rebuild_state_entries(
    plan: &ParameterShapePlan,
    inventory_fault: StateInventoryFault,
) -> Result<OptimizerState, Box<dyn Error>> {
    let mut entries = Vec::new();
    for index in 0..plan.parameter_count() {
        let entry = plan.descriptor(index)?;
        let count = usize::try_from(entry.shape().element_count())?;
        entries.push(OptimizerParameterMomentState::new(
            entry,
            OptimizerMomentStorage::binary32(vec![0.0_f32; count]),
            OptimizerMomentStorage::binary32(vec![0.0_f32; count]),
        ));
    }
    match inventory_fault {
        StateInventoryFault::SwappedDescriptors => entries.swap(0, 1),
        StateInventoryFault::Truncated => {
            entries.pop();
        }
    }
    let cohort_count =
        usize::try_from(super::cohort_layout::CohortLayout::derive(plan)?.cohort_count)?;
    Ok(OptimizerState::fresh(
        OptimizerVariant::AdamW32,
        entries,
        UpdateCohortAgeState::fresh(vec![1.0_f32; cohort_count], vec![1.0_f32; cohort_count]),
        GENERATION_ZERO.to_owned(),
    ))
}

fn persisted_descriptor_artifact(
    plan: &ParameterShapePlan,
    source: &StableParameterSource,
    variant: OptimizerVariant,
) -> Result<OptimizerStateArtifact, Box<dyn Error>> {
    let config = optimizer_configuration(variant)?;
    let admitted = admitted_configuration(plan, config)?;
    let bindings = OptimizerStateBindings::new(plan, &admitted, source)?;
    let state = super::create_state(&config, plan, source)?;
    let payloads = dump_state(
        &bindings,
        &candidate(plan, state)?,
        &initialization_record(plan)?,
    )?;
    descriptor(&payloads)
}

fn build_header_fault(
    plan: &ParameterShapePlan,
    fault: HeaderFault,
) -> Result<
    (
        OptimizerVariant,
        StableParameterSource,
        OptimizerStateAndLedger,
    ),
    Box<dyn Error>,
> {
    let mut binding_variant = OptimizerVariant::AdamW32;
    let mut source = StableParameterSource::new(plan)?;
    let config = optimizer_configuration(OptimizerVariant::AdamW32)?;
    let mut live = candidate(plan, super::create_state(&config, plan, &source)?)?;
    match fault {
        HeaderFault::VariantMismatch => {
            binding_variant = OptimizerVariant::HybridBlockwiseAdamW8Bit;
        }
        HeaderFault::SourceInvalidGeneration => source.set_generation_id("not-a-sha256"),
        HeaderFault::StateGenerationMismatch => source.set_generation_id(GENERATION_ONE),
        HeaderFault::SourceCountMismatch => {
            source.descriptors_mut().pop();
        }
        HeaderFault::SourceDescriptorNameMismatch => {
            let shape = source.descriptors_mut()[0].shape().clone();
            source.descriptors_mut()[0] =
                OptimizerParameterDescriptor::new("foreign.weight".to_owned(), shape);
        }
        HeaderFault::SourceDescriptorShapeMismatch => {
            let name = source.descriptors_mut()[0].canonical_name().to_owned();
            source.descriptors_mut()[0] =
                OptimizerParameterDescriptor::new(name, TensorShape::new(&[1, 1])?);
        }
        HeaderFault::StateInventoryCountMismatch => {
            live = candidate(
                plan,
                rebuild_state_entries(plan, StateInventoryFault::Truncated)?,
            )?;
        }
        HeaderFault::StateDescriptorMismatch => {
            live = candidate(
                plan,
                rebuild_state_entries(plan, StateInventoryFault::SwappedDescriptors)?,
            )?;
        }
    }
    Ok((binding_variant, source, live))
}

fn build_descriptor_fault(
    plan: &ParameterShapePlan,
    source: &StableParameterSource,
    fault: DescriptorFault,
) -> Result<OptimizerStateAndLedger, Box<dyn Error>> {
    let config = optimizer_configuration(OptimizerVariant::AdamW32)?;
    match fault {
        DescriptorFault::PersistedGeneration => {
            let artifact = persisted_descriptor_artifact(plan, source, OptimizerVariant::AdamW32)?;
            let mismatched = OptimizerStateArtifact::new(
                artifact.configuration_sha256(),
                artifact.optimizer_state_compatibility().clone(),
                artifact.optimizer_variant(),
                GENERATION_ONE,
                artifact.state_tensorpack().clone(),
                artifact.neuron_reset_generation_ledger().clone(),
            )?;
            let state =
                super::create_state(&config, plan, source)?.with_persisted_descriptor(mismatched);
            candidate(plan, state)
        }
        DescriptorFault::PersistedVariant => {
            let artifact = persisted_descriptor_artifact(
                plan,
                source,
                OptimizerVariant::HybridBlockwiseAdamW8Bit,
            )?;
            let state =
                super::create_state(&config, plan, source)?.with_persisted_descriptor(artifact);
            candidate(plan, state)
        }
        DescriptorFault::InitializationLineage => {
            let state = super::create_state(&config, plan, source)?;
            Ok(OptimizerStateAndLedger::new(
                state,
                NeuronResetGenerationLedger::root(INITIALIZATION_SHA256)?,
            ))
        }
    }
}

#[test]
fn should_accept_valid_live_state_in_both_authority_and_full_validators()
-> Result<(), Box<dyn Error>> {
    // Given: a valid AdamW32 live state, matching parameter source, and initialization record.
    let plan = tiny_plan()?;
    let source = StableParameterSource::new(&plan)?;
    let config = optimizer_configuration(OptimizerVariant::AdamW32)?;
    let live = candidate(&plan, super::create_state(&config, &plan, &source)?)?;

    // When: both require_live_state_authority and require_live_state inspect the same live state.
    let (authority, full) =
        evaluate_both_validators(&plan, OptimizerVariant::AdamW32, &source, &live)?;

    // Then: both accept the valid state identically.
    assert_eq!(authority, Ok(()));
    assert_eq!(full, Ok(()));
    Ok(())
}

#[rstest]
#[case::variant(
    HeaderFault::VariantMismatch,
    OptimizerStateCodecError::OptimizerVariantMismatch
)]
#[case::source_invalid_generation(
    HeaderFault::SourceInvalidGeneration,
    OptimizerStateCodecError::State(OptimizerStateError::InvalidParameterGenerationId)
)]
#[case::state_generation(
    HeaderFault::StateGenerationMismatch,
    OptimizerStateCodecError::ParameterGenerationMismatch
)]
#[case::source_count(
    HeaderFault::SourceCountMismatch,
    OptimizerStateCodecError::State(OptimizerStateError::ParameterPlanMismatch)
)]
#[case::source_descriptor_name(
    HeaderFault::SourceDescriptorNameMismatch,
    OptimizerStateCodecError::State(OptimizerStateError::ParameterPlanMismatch)
)]
#[case::source_descriptor_shape(
    HeaderFault::SourceDescriptorShapeMismatch,
    OptimizerStateCodecError::State(OptimizerStateError::ParameterPlanMismatch)
)]
#[case::state_inventory_count(
    HeaderFault::StateInventoryCountMismatch,
    OptimizerStateCodecError::StateInventoryMismatch
)]
#[case::state_descriptor(
    HeaderFault::StateDescriptorMismatch,
    OptimizerStateCodecError::StateInventoryMismatch
)]
fn should_match_full_live_state_refusal_when_header_or_inventory_faults_are_planted(
    #[case] fault: HeaderFault,
    #[case] expected_error: OptimizerStateCodecError,
) -> Result<(), Box<dyn Error>> {
    // Given: a live state or source mutated with one variant, generation, or inventory fault.
    let plan = tiny_plan()?;
    let (binding_variant, source, live) = build_header_fault(&plan, fault)?;

    // When: both require_live_state_authority and require_live_state evaluate the same inputs.
    let (authority, full) = evaluate_both_validators(&plan, binding_variant, &source, &live)?;

    // Then: both return the exact same typed refusal.
    assert_eq!(authority, Err(expected_error.clone()));
    assert_eq!(full, Err(expected_error));
    Ok(())
}

#[rstest]
#[case::persisted_generation(
    DescriptorFault::PersistedGeneration,
    OptimizerStateCodecError::ParameterGenerationMismatch
)]
#[case::persisted_variant(
    DescriptorFault::PersistedVariant,
    OptimizerStateCodecError::CompatibilityMismatch("optimizer_variant")
)]
#[case::initialization_lineage(
    DescriptorFault::InitializationLineage,
    OptimizerStateCodecError::InitializationLineageMismatch
)]
fn should_match_full_live_state_refusal_when_descriptor_or_lineage_faults_are_planted(
    #[case] fault: DescriptorFault,
    #[case] expected_error: OptimizerStateCodecError,
) -> Result<(), Box<dyn Error>> {
    // Given: a live state with a planted persisted-descriptor or initialization-lineage fault.
    let plan = tiny_plan()?;
    let source = StableParameterSource::new(&plan)?;
    let live = build_descriptor_fault(&plan, &source, fault)?;

    // When: both require_live_state_authority and require_live_state evaluate the same inputs.
    let (authority, full) =
        evaluate_both_validators(&plan, OptimizerVariant::AdamW32, &source, &live)?;

    // Then: both return the exact same typed refusal.
    assert_eq!(authority, Err(expected_error.clone()));
    assert_eq!(full, Err(expected_error));
    Ok(())
}

#[test]
fn should_match_full_live_state_compatibility_refusal_when_persisted_descriptor_compatibility_differs()
-> Result<(), Box<dyn Error>> {
    // Given: a live state whose persisted descriptor carries foreign compatibility metadata.
    let plan = tiny_plan()?;
    let source = StableParameterSource::new(&plan)?;
    let other_model = crate::test_support::model_configuration(4, 4, 12, 1, 2, true)?;
    let other_plan = ParameterShapePlan::new(&other_model);
    let other_source = StableParameterSource::new(&other_plan)?;
    let foreign_artifact =
        persisted_descriptor_artifact(&other_plan, &other_source, OptimizerVariant::AdamW32)?;
    let config = optimizer_configuration(OptimizerVariant::AdamW32)?;
    let state =
        super::create_state(&config, &plan, &source)?.with_persisted_descriptor(foreign_artifact);
    let live = candidate(&plan, state)?;

    // When: both require_live_state_authority and require_live_state evaluate the foreign descriptor.
    let (authority, full) =
        evaluate_both_validators(&plan, OptimizerVariant::AdamW32, &source, &live)?;

    // Then: both return the exact same CompatibilityMismatch("model_sha256") refusal.
    assert_eq!(
        authority,
        Err(OptimizerStateCodecError::CompatibilityMismatch(
            "model_sha256"
        ))
    );
    assert_eq!(
        full,
        Err(OptimizerStateCodecError::CompatibilityMismatch(
            "model_sha256"
        ))
    );
    Ok(())
}
