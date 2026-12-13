//! Backend-neutral proofs for rust_burn optimizer-state construction.

use std::cell::{Cell, RefCell};
use std::error::Error;

use kamerton_configuration::{
    AdmittedConfiguration, OptimizerVariant, ParameterShapePlan, configuration_sha256,
};
use kamerton_contracts::v1::ElementDataType;

use super::*;

#[cfg(any(feature = "cpu", feature = "rocm"))]
#[test]
fn should_keep_nested_causes_when_reset_cannot_construct_parameter_state() {
    use kamerton_host_optimizer::resident::ResidentLayoutError;
    // Given: layout, source, and adapter refusals carry different recovery information.
    let layout = ResidentLayoutError::ParameterPlanMismatch;
    let source = OptimizerParameterSourceError::IndexOutOfRange;
    let adapter = OptimizerStateAllocationError::UnsupportedDescriptor;
    // When: fresh-state construction reports each through the public reset boundary.
    let refused_layout = OptimizerResetError::from(layout);
    let refused_source = OptimizerResetError::from(source.clone());
    let refused_adapter = OptimizerResetError::from(OptimizerStateError::from(adapter.clone()));
    // Then: a layout mismatch is a leaf, while providers remain inspectable typed causes.
    assert_eq!(
        refused_layout,
        OptimizerResetError::ParameterState(OptimizerStateError::ParameterPlanMismatch)
    );
    let cases: [(OptimizerResetError, &dyn Error); 2] =
        [(refused_source, &source), (refused_adapter, &adapter)];
    for (refusal, leaf) in cases {
        let state = refusal
            .source()
            .and_then(|cause| cause.downcast_ref::<OptimizerStateError>());
        assert!(state.is_some_and(|state| {
            state
                .source()
                .is_some_and(|cause| cause.to_string() == leaf.to_string())
        }));
        assert_eq!(
            refusal.to_string(),
            format!(
                "parameter state refused: {}",
                state.map(ToString::to_string).unwrap_or_default()
            )
        );
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
#[test]
fn should_report_distinct_recovery_reasons_when_a_reset_is_refused() {
    use kamerton_host_optimizer::reset::ResetFailureKind as Failure;
    // Given: each refused reset has a different reason and none publishes a candidate.
    let cases = [
        (Failure::InvalidSelection, "reset selection is invalid"),
        (
            Failure::GenerationExhausted,
            "reset generation exceeds the PRNG-001 domain",
        ),
        (
            Failure::ParameterGenerationUnchanged,
            "reset did not advance the parameter generation",
        ),
        (
            Failure::ExtentUnrepresentable,
            "reset extent is not representable on this target",
        ),
        (
            Failure::AllocationFailed,
            "complete reset candidate allocation failed",
        ),
        (
            Failure::InvalidAuthority("generation"),
            "invalid reset authority: generation",
        ),
        (
            Failure::InvalidMaterial("shape"),
            "invalid reset material: shape",
        ),
    ];
    // When: the engine translates the shared planning error for its public caller.
    for (failure, expected) in cases {
        let refusal = OptimizerResetError::from(failure);
        // Then: the reason survives translation without inventing a nested failure.
        assert_eq!(refusal.to_string(), expected);
        assert!(refusal.source().is_none());
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
#[test]
fn should_preserve_continuity_provider_and_transition_causes_when_reset_fails() {
    use kamerton_contracts::v1::NeuronResetGenerationLedgerError;
    // Given: the ledger, provider and numeric transition can independently refuse a reset.
    let ledger = NeuronResetGenerationLedgerError::InvalidLedger;
    let provider = OptimizerResetMaterialProviderError::Refused;
    let step = OptimizerStepError::NonFiniteStepValue;
    // When: each refusal crosses the same public reset boundary.
    let cases = [
        (
            OptimizerResetError::from(ledger),
            "reset continuity refused: ",
            ledger.to_string(),
        ),
        (
            OptimizerResetError::from(provider),
            "",
            provider.to_string(),
        ),
        (
            OptimizerResetError::from(step.clone()),
            "reset transition refused: ",
            step.to_string(),
        ),
    ];
    // Then: the diagnostic identifies the original cause and exposes it to callers.
    for (refusal, prefix, expected) in cases {
        assert_eq!(refusal.to_string(), format!("{prefix}{expected}"));
        assert_eq!(refusal.source().map(ToString::to_string), Some(expected));
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct RecordedAllocation {
    descriptor: OptimizerStateTensorDescriptor,
    initial_value: OptimizerStateInitialValue,
}

struct RecordingContext {
    descriptors: Vec<OptimizerParameterDescriptor>,
    generation: String,
    configuration_sha256: String,
    allocations: RefCell<Vec<RecordedAllocation>>,
    synchronize_count: Cell<u64>,
    change_authority_after_sync: bool,
}

impl RecordingContext {
    fn new(configuration: &AdmittedConfiguration) -> Result<Self, Box<dyn Error>> {
        let plan = ParameterShapePlan::new(configuration.model_configuration());
        let mut descriptors = Vec::new();
        for index in 0..plan.parameter_count() {
            let descriptor = plan.descriptor(index)?;
            descriptors.push(OptimizerParameterDescriptor::new(
                descriptor.canonical_name().to_owned(),
                descriptor.shape().clone(),
            ));
        }
        Ok(Self {
            descriptors,
            generation: "a".repeat(64),
            configuration_sha256: configuration.configuration_sha256().to_owned(),
            allocations: RefCell::new(Vec::new()),
            synchronize_count: Cell::new(0),
            change_authority_after_sync: false,
        })
    }

    fn allocations(&self) -> std::cell::Ref<'_, Vec<RecordedAllocation>> {
        self.allocations.borrow()
    }
}

impl OptimizerParameterSource for RecordingContext {
    fn parameter_count(&self) -> Result<u64, OptimizerParameterSourceError> {
        u64::try_from(self.descriptors.len())
            .map_err(|_error| OptimizerParameterSourceError::AllocationFailed)
    }

    fn parameter_generation_id(&self) -> Result<String, OptimizerParameterSourceError> {
        Ok(self.generation.clone())
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerParameterDescriptor, OptimizerParameterSourceError> {
        let index = usize::try_from(index)
            .map_err(|_error| OptimizerParameterSourceError::IndexOutOfRange)?;
        self.descriptors
            .get(index)
            .cloned()
            .ok_or(OptimizerParameterSourceError::IndexOutOfRange)
    }
}

impl OptimizerStateAllocationPort for RecordingContext {
    type Allocation = usize;

    fn authority(
        &self,
    ) -> Result<OptimizerStateAllocationAuthority, OptimizerStateAllocationError> {
        let generation = if self.change_authority_after_sync && self.synchronize_count.get() != 0 {
            "b".repeat(64)
        } else {
            self.generation.clone()
        };
        Ok(OptimizerStateAllocationAuthority::new(
            self.configuration_sha256.clone(),
            generation,
        ))
    }

    fn allocate(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        initial_value: OptimizerStateInitialValue,
    ) -> Result<Self::Allocation, OptimizerStateAllocationError> {
        let mut allocations = self.allocations.borrow_mut();
        let index = allocations.len();
        allocations.push(RecordedAllocation {
            descriptor: descriptor.clone(),
            initial_value,
        });
        Ok(index)
    }

    fn synchronize(&self) -> Result<(), OptimizerStateAllocationError> {
        self.synchronize_count
            .set(self.synchronize_count.get().saturating_add(1));
        Ok(())
    }
}

#[test]
fn should_publish_complete_binary32_inventory_when_adamw32_state_is_created()
-> Result<(), Box<dyn Error>> {
    // Given: one retained AdamW32 configuration and matching immutable parameter authority.
    let configuration = admit(&crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "2a",
        "fp32",
        "configuration",
    )?)?;
    let context = RecordingContext::new(&configuration)?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());

    // When: rust_burn constructs the complete backend-neutral private candidate.
    let state = create_state(&configuration, &context, &context)?;

    // Then: every canonical parameter has two fp32 moments and the dense age root is exact.
    assert_eq!(state.optimizer_variant(), OptimizerVariant::AdamW32);
    assert_eq!(
        state.parameter_states().len() as u64,
        plan.parameter_count()
    );
    assert_eq!(state.parameter_generation_id(), "a".repeat(64));
    assert!(state.parameter_states().iter().all(|parameter| {
        parameter.first_moment().storage_kind() == OptimizerMomentStorageKind::Binary32
            && parameter.second_moment().storage_kind() == OptimizerMomentStorageKind::Binary32
    }));
    assert_eq!(
        state.cohort_ages().cohort_count(),
        expected_cohort_count(&configuration)?
    );
    assert_eq!(
        state
            .cohort_ages()
            .first_beta_product()
            .descriptor()
            .canonical_name(),
        "optimizer_state.first_beta_product"
    );
    assert_eq!(
        state.cohort_ages().update_count().descriptor().data_type(),
        ElementDataType::Unsigned64
    );
    assert_eq!(context.synchronize_count.get(), 1);
    assert_eq!(
        context.allocations().len() as u64,
        2 * plan.parameter_count() + 3
    );
    Ok(())
}

#[test]
fn should_use_exact_shared_q8_layout_when_hybrid_state_is_created() -> Result<(), Box<dyn Error>> {
    // Given: the retained hybrid-q8 configuration and its canonical parameter plan.
    let configuration = admit(&crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "3",
        "bf16",
        "configuration",
    )?)?;
    let context = RecordingContext::new(&configuration)?;

    // When: the complete state is constructed through the recording allocation port.
    let state = create_state(&configuration, &context, &context)?;

    // Then: eligible matrices use shared signed/unsigned codebook identities and exact fills.
    assert_eq!(
        state.optimizer_variant(),
        OptimizerVariant::HybridBlockwiseAdamW8Bit
    );
    let q8_parameters: Vec<_> = state
        .parameter_states()
        .iter()
        .filter(|parameter| {
            parameter.first_moment().storage_kind() == OptimizerMomentStorageKind::BlockwiseQ8
        })
        .collect();
    assert!(!q8_parameters.is_empty());
    for parameter in q8_parameters {
        let first = parameter
            .first_moment()
            .blockwise_q8()
            .ok_or("missing first q8 state")?;
        let second = parameter
            .second_moment()
            .blockwise_q8()
            .ok_or("missing second q8 state")?;
        assert_eq!(first.block_size(), 256);
        assert_eq!(
            first.codebook_payload_sha256(),
            kamerton_dtypes::SIGNED_Q8_CODEBOOK_SHA256
        );
        assert_eq!(
            second.codebook_payload_sha256(),
            kamerton_dtypes::UNSIGNED_Q8_CODEBOOK_SHA256
        );
        assert_eq!(
            first.moment_code().descriptor().shape(),
            parameter.parameter_descriptor().shape()
        );
        assert_eq!(
            second.moment_code().descriptor().shape(),
            parameter.parameter_descriptor().shape()
        );
    }
    let allocations = context.allocations();
    assert!(allocations.iter().any(|allocation| {
        allocation.initial_value == OptimizerStateInitialValue::FirstMomentPositiveZeroCode
            && allocation.descriptor.data_type() == ElementDataType::Unsigned8
    }));
    assert!(allocations.iter().any(|allocation| {
        allocation.initial_value == OptimizerStateInitialValue::SecondMomentZeroCode
            && allocation.descriptor.data_type() == ElementDataType::Unsigned8
    }));
    Ok(())
}

#[test]
fn should_refuse_before_allocation_when_configuration_has_no_optimizer()
-> Result<(), Box<dyn Error>> {
    // Given: one authenticated graph-only configuration and matching parameter observations.
    let configuration = admit(&crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "1a",
        "bf16",
        "configuration",
    )?)?;
    let context = RecordingContext::new(&configuration)?;

    // When: optimizer-state construction is requested.
    let observed = create_state(&configuration, &context, &context);

    // Then: the graph-only record is refused with no allocation or synchronization side effect.
    assert!(matches!(
        observed,
        Err(OptimizerStateError::MissingOptimizerConfiguration)
    ));
    assert!(context.allocations().is_empty());
    assert_eq!(context.synchronize_count.get(), 0);
    Ok(())
}

#[test]
fn should_refuse_before_allocation_when_adapter_configuration_is_foreign()
-> Result<(), Box<dyn Error>> {
    // Given: a valid source whose allocation port is bound to another configuration identity.
    let configuration = admit(&crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "2a",
        "fp32",
        "configuration",
    )?)?;
    let mut context = RecordingContext::new(&configuration)?;
    context.configuration_sha256 = "b".repeat(64);

    // When: rust_burn authenticates the candidate authority before allocation.
    let observed = create_state(&configuration, &context, &context);

    // Then: the foreign adapter is refused without a partial private allocation roster.
    assert!(matches!(
        observed,
        Err(OptimizerStateError::AllocationAuthorityMismatch)
    ));
    assert!(context.allocations().is_empty());
    assert_eq!(context.synchronize_count.get(), 0);
    Ok(())
}

#[test]
fn should_return_no_state_when_authority_changes_after_synchronization()
-> Result<(), Box<dyn Error>> {
    // Given: a matching adapter that reports a changed generation after its terminal sync.
    let configuration = admit(&crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "2a",
        "fp32",
        "configuration",
    )?)?;
    let mut context = RecordingContext::new(&configuration)?;
    context.change_authority_after_sync = true;

    // When: the state factory completes private allocation and reauthenticates authority.
    let observed = create_state(&configuration, &context, &context);

    // Then: no complete state is returned from the changed transaction.
    assert!(matches!(
        observed,
        Err(OptimizerStateError::AuthorityChanged)
    ));
    assert_eq!(context.synchronize_count.get(), 1);
    Ok(())
}

fn admit(bytes: &[u8]) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let digest = configuration_sha256(bytes);
    Ok(AdmittedConfiguration::admit(
        bytes,
        u64::try_from(bytes.len())?,
        &digest,
    )?)
}

fn expected_cohort_count(configuration: &AdmittedConfiguration) -> Result<u64, Box<dyn Error>> {
    let model = configuration.model_configuration();
    let model_width = u64::try_from(model.model_width())?;
    let intermediate_width = u64::try_from(model.intermediate_width())?;
    let block_count = u64::try_from(model.block_count())?;
    let output_width = u64::try_from(model.output_width())?;
    Ok(2 * model_width + block_count * (model_width + intermediate_width) + output_width)
}
