//! Native saved-state history survives authenticated checkpoint loading and later optimizer steps.

use super::super::operation_error::OperationFailureClass;
use super::super::optimizer::native_optimizer_test_support::{SnapshotFixture, apply, snapshot};
use super::super::optimizer::optimizer_parameter_source::RegistryParameterSource;
use super::super::training::when_train_step_is_composed_tests::loaded;
use super::native_reset::{PreparedReset, ResetAction};
use crate::configuration::{OptimizerVariant, ParameterShapePlan};
use crate::{engine, optimizer};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32_adamw(false, false, None)]
#[case::bf16_hybrid(true, true, None)]
#[case::after_update(false, false, Some(false))]
#[case::after_frozen_update(true, true, Some(true))]
fn should_retain_last_reset_event_when_native_checkpoint_has_a_later_optimizer_generation(
    #[case] bf16: bool,
    #[case] hybrid: bool,
    #[case] update: Option<bool>,
) -> Result<(), Box<dyn Error>> {
    // Given: an actual reset followed optionally by a real changed-byte or all-frozen optimizer update.
    let variant = if hybrid {
        OptimizerVariant::HybridBlockwiseAdamW8Bit
    } else {
        OptimizerVariant::AdamW32
    };
    let mut fixture = loaded(variant, bf16)?;
    let event = reset_once(&mut fixture)?;
    let saved_generation = fixture.engine.parameter_generation_id().to_owned();
    if let Some(all_frozen) = update {
        apply(&mut fixture, all_frozen)?;
    }
    let before = snapshot(&fixture)?;
    // When: exact complete native checkpoint members load and saved history is joined independently.
    let (restored, state) = restore(&fixture)?;
    let decoded = optimizer::authenticate_reset_history(
        &ParameterShapePlan::new(fixture.configuration.model_configuration()),
        variant,
        &fixture.initialization_record,
        state.neuron_reset_generation_ledger(),
        Some((&event, &optimizer::PayloadIdentity::from_bytes(&event)?)),
    )?
    .ok_or("event")?;
    // Then: the event keeps its earlier generation; no second reset or implicit generation replacement occurs.
    assert_eq!(decoded.post_parameter_generation_id(), saved_generation);
    assert_eq!(
        restored.parameter_generation_id(),
        fixture.engine.parameter_generation_id()
    );
    assert_eq!(
        restored.parameter_registry().parameter_fingerprint_sha256(),
        fixture
            .engine
            .parameter_registry()
            .parameter_fingerprint_sha256()
    );
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count(),
        u64::from(update.is_some())
    );
    assert_eq!(
        state.neuron_reset_generation_ledger().entries()[0].neuron_reset_generation(),
        1
    );
    assert_eq!(
        restored.parameter_generation_id() != saved_generation,
        update.is_some()
    );
    assert_eq!(snapshot(&fixture)?, before);
    Ok(())
}

fn reset_once(fixture: &mut SnapshotFixture) -> Result<Vec<u8>, Box<dyn Error>> {
    let before = snapshot(fixture)?;
    let coordinates = [optimizer::OptimizerResetCoordinate::new(0, 0)];
    let prepared = PreparedReset::prepare(
        &fixture.engine,
        &fixture.optimizer,
        &fixture.initialization_record,
        &fixture.configuration,
        ResetAction {
            coordinates: &coordinates,
            ledger: before.1.neuron_reset_generation_ledger_bytes(),
            request_sha256: &"c".repeat(64),
        },
    )?;
    let result = prepared.adopt(&mut fixture.engine, &mut fixture.optimizer)?;
    result
        .members
        .into_iter()
        .find(|(role, _)| *role == "neuron_reset_event")
        .map(|(_, bytes)| bytes)
        .ok_or_else(|| "event".into())
}

fn restore(
    fixture: &SnapshotFixture,
) -> Result<
    (
        engine::InitializedEngine,
        optimizer::OptimizerStateAndLedger,
    ),
    Box<dyn Error>,
> {
    let (parameters, payloads) = snapshot(fixture)?;
    let model = fixture.configuration.model_configuration();
    let input =
        crate::test_support::initialization_input(fixture.initialization_record.parameter_seed())?;
    let initialization_configuration =
        super::when_reset_is_composed_tests::configuration(&fixture.configuration)?;
    let mut restored = engine::initialize(&initialization_configuration, &input)?;
    engine::load_state(
        &mut restored,
        model,
        parameters.bytes(),
        parameters.artifact(),
    )?;
    let plan = ParameterShapePlan::new(model);
    let source = RegistryParameterSource::new(restored.parameter_registry());
    let bindings = optimizer::OptimizerStateBindings::new(&plan, &fixture.configuration, &source)?;
    let state = optimizer::load_state(
        &bindings,
        &payloads,
        payloads.descriptor_bytes().len() as u64,
        &sha256_hex(payloads.descriptor_bytes()),
        &fixture.initialization_record,
    )?;
    Ok((restored, state))
}

#[rstest]
#[case::encoding(optimizer::OptimizerStateCodecError::InvalidResetEvent.into(), OperationFailureClass::Io)]
#[case::authentication(optimizer::OptimizerStateCodecError::ResetEventAuthenticationFailed.into(), OperationFailureClass::Io)]
#[case::selection(
    optimizer::OptimizerResetError::InvalidSelection,
    OperationFailureClass::Usage
)]
#[case::lineage(
    optimizer::OptimizerResetError::InvalidAuthority("last reset event lineage"),
    OperationFailureClass::Usage
)]
fn should_preserve_refusal_class_when_saved_reset_event_admission_fails(
    #[case] error: optimizer::OptimizerResetError,
    #[case] expected: OperationFailureClass,
) {
    // Given: distinct authenticated-container and semantic saved-history defects.
    // When: native typed admission reaches the existing process failure projection.
    let observed = super::super::operation_error::OperationFailure::from(error);
    // Then: it retains I/O versus usage rather than publishing numerical or unsupported capability claims.
    assert_eq!(
        std::mem::discriminant(&observed.class),
        std::mem::discriminant(&expected)
    );
}
