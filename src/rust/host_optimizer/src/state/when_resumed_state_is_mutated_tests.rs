//! Successful mutation switches producer identity; failed transactions preserve source state.

use super::persistence_test_support::{
    admitted_configuration, candidate, descriptor, initialization_record, load_exact,
};
use super::reset_test_support::{
    CONFIGURATION_SHA256, DeterministicMaterialProvider, ProviderFault, ResetFixture,
    StagedTransaction, staged,
};
use super::step_test_support::{StepFixture, TransactionFault};
use super::{
    OptimizerParameterSource, OptimizerResetCoordinate, OptimizerStateAndLedger,
    OptimizerStateBindings, create_state, dump_state, reset_state,
};
use crate::configuration::{AdmittedConfiguration, OptimizerConfiguration, OptimizerVariant};
use rstest::rstest;
use std::{cell::Cell, error::Error, rc::Rc};

fn changed_step_policy(
    original: OptimizerConfiguration,
) -> Result<OptimizerConfiguration, Box<dyn Error>> {
    Ok(OptimizerConfiguration::new(
        original.optimizer_variant(),
        0.25,
        f64::from(original.beta_one()),
        f64::from(original.beta_two()),
        0.125,
        0.25,
    )?)
}

#[rstest]
#[case::adamw32(false, false)]
#[case::hybrid(true, false)]
#[case::all_frozen_receipt(false, true)]
fn should_publish_destination_identity_only_after_successful_optimizer_apply(
    #[case] hybrid: bool,
    #[case] all_frozen: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a consumed source snapshot and compatible target step policy.
    let mut fixture = if hybrid {
        StepFixture::hybrid(0, 0.5, false)?
    } else {
        StepFixture::adamw32(0.5)?
    };
    let ResumedPolicyFixture {
        source_configuration: source,
        destination_configuration: target,
        lineage,
        bytes,
        resumed,
    } = resume_under_changed_policy(&mut fixture)?;
    let freeze = if all_frozen {
        fixture.all_frozen()?
    } else {
        fixture.freeze(&[])?
    };
    // When: one complete apply succeeds, including the all-frozen update-receipt case.
    let applied = fixture.apply(
        resumed.optimizer_state(),
        &freeze,
        &fixture.parameters.parameter_generation_id()?,
        TransactionFault::default(),
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(0)),
    )?;
    let (parameters, state) = applied.into_parts();
    let (_, ledger) = resumed.into_parts();
    let next = OptimizerStateAndLedger::new(state, ledger);
    let saved = dump_state(
        &OptimizerStateBindings::new(&fixture.plan, &target, parameters.as_ref())?,
        &next,
        &lineage,
    )?;
    // Then: the new descriptor names the target while consumed-source provenance and seed lineage survive.
    assert_ne!(bytes, saved);
    assert_eq!(
        descriptor(&saved)?.configuration_sha256(),
        target.configuration_sha256()
    );
    assert_eq!(
        next.optimizer_state().source_state_configuration_sha256(),
        Some(source.configuration_sha256())
    );
    assert_eq!(next.optimizer_state().cohort_ages().update_count(), 1);
    assert_eq!(
        next.neuron_reset_generation_ledger()
            .initialization_event_identity_sha256(),
        lineage.sha256()?
    );
    Ok(())
}

struct ResumedPolicyFixture {
    source_configuration: AdmittedConfiguration,
    destination_configuration: AdmittedConfiguration,
    lineage: crate::configuration::InitializationRecord,
    bytes: super::OptimizerStateArtifactPayloads,
    resumed: OptimizerStateAndLedger,
}

fn resume_under_changed_policy(
    fixture: &mut StepFixture,
) -> Result<ResumedPolicyFixture, Box<dyn Error>> {
    let source_configuration = admitted_configuration(&fixture.plan, fixture.configuration)?;
    let lineage = initialization_record(&fixture.plan)?;
    let initial = candidate(
        &fixture.plan,
        create_state(&fixture.configuration, &fixture.plan, &fixture.parameters)?,
    )?;
    let bytes = dump_state(
        &OptimizerStateBindings::new(&fixture.plan, &source_configuration, &fixture.parameters)?,
        &initial,
        &lineage,
    )?;
    fixture.configuration = changed_step_policy(fixture.configuration)?;
    let destination_configuration = admitted_configuration(&fixture.plan, fixture.configuration)?;
    let resumed = load_exact(
        &OptimizerStateBindings::new(
            &fixture.plan,
            &destination_configuration,
            &fixture.parameters,
        )?,
        &bytes,
    )?;
    Ok(ResumedPolicyFixture {
        source_configuration,
        destination_configuration,
        lineage,
        bytes,
        resumed,
    })
}

#[test]
fn should_preserve_source_descriptor_when_apply_completion_fails() -> Result<(), Box<dyn Error>> {
    // Given: resumed state under another compatible policy and a failing transaction completion.
    let mut fixture = StepFixture::adamw32(0.5)?;
    let ResumedPolicyFixture {
        source_configuration: source,
        destination_configuration: target,
        lineage,
        bytes,
        resumed,
    } = resume_under_changed_policy(&mut fixture)?;
    let bindings = OptimizerStateBindings::new(&fixture.plan, &target, &fixture.parameters)?;
    // When: candidate completion refuses after private parameter writes.
    let result = fixture.apply(
        resumed.optimizer_state(),
        &fixture.freeze(&[])?,
        &fixture.parameters.parameter_generation_id()?,
        TransactionFault {
            fail_completion: true,
            ..Default::default()
        },
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(0)),
    );
    // Then: no candidate is exposed and an unchanged save retains every source member and identity.
    assert!(result.is_err());
    assert_eq!(dump_state(&bindings, &resumed, &lineage)?, bytes);
    assert_eq!(
        resumed
            .optimizer_state()
            .source_state_configuration_sha256(),
        Some(source.configuration_sha256())
    );
    Ok(())
}

fn resumed_reset_fixture() -> Result<
    (
        ResetFixture,
        AdmittedConfiguration,
        AdmittedConfiguration,
        super::OptimizerStateArtifactPayloads,
    ),
    Box<dyn Error>,
> {
    let mut fixture = ResetFixture::new(OptimizerVariant::AdamW32)?;
    let source = admitted_configuration(&fixture.plan, fixture.configuration)?;
    let bytes = dump_state(
        &OptimizerStateBindings::new(&fixture.plan, &source, &fixture.source)?,
        &fixture.current,
        &fixture.initialization_record,
    )?;
    fixture.configuration = changed_step_policy(fixture.configuration)?;
    let target = admitted_configuration(&fixture.plan, fixture.configuration)?;
    fixture.current = super::load_state(
        &OptimizerStateBindings::new(&fixture.plan, &target, &fixture.source)?,
        &bytes,
        bytes.descriptor_bytes().len() as u64,
        &kamerton_cryptography::sha256_hex(bytes.descriptor_bytes()),
        &fixture.initialization_record,
    )?;
    Ok((fixture, source, target, bytes))
}

#[rstest]
#[case::successful(false)]
#[case::completion_failure(true)]
fn should_switch_reset_producer_only_after_successful_completion(
    #[case] fails: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: resumed nonfresh state with ordinary source seed lineage and a compatible target.
    let (fixture, source, target, bytes) = resumed_reset_fixture()?;
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    let provider = DeterministicMaterialProvider::new(
        fixture.plan,
        ProviderFault::None,
        Rc::new(Cell::new(0)),
    );
    let mut request = fixture.request(&coordinates);
    assert_eq!(request.configuration_sha256, CONFIGURATION_SHA256);
    request.configuration_sha256 = target.configuration_sha256();
    // When: reset material and parameter transaction are processed atomically.
    let result = reset_state(
        &fixture.plan,
        &fixture.configuration,
        target.configuration_sha256(),
        request,
        &provider,
        staged(StagedTransaction::new(
            &fixture.plan,
            Rc::new(Cell::new(0)),
            fails,
        )?),
    );
    // Then: failure retains source bytes; success publishes target identity with the source lineage.
    if fails {
        assert!(result.is_err());
        assert_eq!(
            dump_state(
                &OptimizerStateBindings::new(&fixture.plan, &target, &fixture.source)?,
                &fixture.current,
                &fixture.initialization_record
            )?,
            bytes
        );
    } else {
        let reset = result?;
        let saved = dump_state(
            &OptimizerStateBindings::new(&fixture.plan, &target, reset.parameter_source())?,
            reset.state_and_ledger(),
            &fixture.initialization_record,
        )?;
        assert_eq!(
            descriptor(&saved)?.configuration_sha256(),
            target.configuration_sha256()
        );
        assert_eq!(
            reset
                .state_and_ledger()
                .optimizer_state()
                .source_state_configuration_sha256(),
            Some(source.configuration_sha256())
        );
        assert_eq!(reset.event().parameter_seed(), "0x0000000000000123");
        assert_eq!(
            reset.event().initialization_event_identity_sha256(),
            fixture.initialization_record.sha256()?
        );
    }
    Ok(())
}

struct ResetPortCounters {
    coordinates: [OptimizerResetCoordinate; 1],
    calls: Rc<Cell<usize>>,
    writes: Rc<Cell<usize>>,
    provider: DeterministicMaterialProvider,
}

fn reset_port_counters(plan: crate::configuration::ParameterShapePlan) -> ResetPortCounters {
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    let calls = Rc::new(Cell::new(0));
    let writes = Rc::new(Cell::new(0));
    let provider = DeterministicMaterialProvider::new(plan, ProviderFault::None, Rc::clone(&calls));
    ResetPortCounters {
        coordinates,
        calls,
        writes,
        provider,
    }
}

#[test]
fn should_reject_foreign_reset_seed_lineage_before_provider_or_parameter_writes()
-> Result<(), Box<dyn Error>> {
    // Given: valid current state and a different ordinary seed record for the same model.
    let fixture = ResetFixture::new(OptimizerVariant::AdamW32)?;
    let wrong =
        crate::test_support::initialization_record(fixture.plan.model_configuration(), 0x124)?;
    let ResetPortCounters {
        coordinates,
        calls,
        writes,
        provider,
    } = reset_port_counters(fixture.plan);
    let mut request = fixture.request(&coordinates);
    request.initialization_record = &wrong;
    // When: reset validates ordinary source lineage before asking for material.
    let result = reset_state(
        &fixture.plan,
        &fixture.configuration,
        CONFIGURATION_SHA256,
        request,
        &provider,
        staged(StagedTransaction::new(
            &fixture.plan,
            Rc::clone(&writes),
            false,
        )?),
    );
    // Then: neither a fresh seed fallback nor any external provider/parameter mutation occurs.
    assert!(matches!(
        result,
        Err(super::OptimizerResetError::InvalidAuthority(
            "ordinary initialization lineage"
        ))
    ));
    assert_eq!(calls.get(), 0);
    assert_eq!(writes.get(), 0);
    Ok(())
}

#[test]
fn should_preserve_accumulated_beta_authority_before_and_after_native_apply()
-> Result<(), Box<dyn Error>> {
    // Given: loaded state and its first lawful update, both carrying the admitted continuation contract.
    let mut fixture = StepFixture::adamw32(0.5)?;
    let config = admitted_configuration(&fixture.plan, fixture.configuration)?;
    let lineage = initialization_record(&fixture.plan)?;
    let initial = candidate(
        &fixture.plan,
        create_state(&fixture.configuration, &fixture.plan, &fixture.parameters)?,
    )?;
    let bindings = OptimizerStateBindings::new(&fixture.plan, &config, &fixture.parameters)?;
    let bytes = dump_state(&bindings, &initial, &lineage)?;
    let resumed = load_exact(&bindings, &bytes)?;
    let freeze = fixture.freeze(&[])?;
    let generation = fixture.parameters.parameter_generation_id()?;
    let applied = fixture.apply(
        resumed.optimizer_state(),
        &freeze,
        &generation,
        TransactionFault::default(),
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(0)),
    )?;
    fixture.configuration =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.5, 0.999, 1.0e-8, 0.1)?;
    // When: callers try to bypass resume compatibility by changing beta policy at the native apply boundary.
    for state in [resumed.optimizer_state(), applied.optimizer_state()] {
        let writes = Rc::new(Cell::new(0));
        let result = fixture.apply(
            state,
            &freeze,
            &generation,
            TransactionFault::default(),
            Rc::clone(&writes),
            Rc::new(Cell::new(0)),
        );
        // Then: accumulated beta products cannot be reinterpreted and no staged write starts.
        assert!(matches!(
            result,
            Err(super::OptimizerStepError::OptimizerState(
                super::OptimizerStateCodecError::CompatibilityMismatch("beta_one")
            ))
        ));
        assert_eq!(writes.get(), 0);
    }
    assert_eq!(dump_state(&bindings, &resumed, &lineage)?, bytes);
    Ok(())
}

#[test]
fn should_refuse_incompatible_native_reset_and_save_without_changing_source_state()
-> Result<(), Box<dyn Error>> {
    // Given: resumed state whose accumulated products bind the source beta pair.
    let (mut fixture, _, target, bytes) = resumed_reset_fixture()?;
    fixture.configuration =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.25, 0.5, 0.95, 0.125, 0.25)?;
    let incompatible = admitted_configuration(&fixture.plan, fixture.configuration)?;
    let ResetPortCounters {
        coordinates,
        calls,
        writes,
        provider,
    } = reset_port_counters(fixture.plan);
    let mut request = fixture.request(&coordinates);
    request.configuration_sha256 = incompatible.configuration_sha256();
    // When: a direct reset or save substitutes a different beta pair after successful resume.
    let reset = reset_state(
        &fixture.plan,
        &fixture.configuration,
        incompatible.configuration_sha256(),
        request,
        &provider,
        staged(StagedTransaction::new(
            &fixture.plan,
            Rc::clone(&writes),
            false,
        )?),
    );
    let save = dump_state(
        &OptimizerStateBindings::new(&fixture.plan, &incompatible, &fixture.source)?,
        &fixture.current,
        &fixture.initialization_record,
    );
    // Then: both boundaries refuse before mutation; a compatible retry still emits original source bytes.
    assert!(matches!(
        reset,
        Err(super::OptimizerResetError::OptimizerState(
            super::OptimizerStateCodecError::CompatibilityMismatch("beta_one")
        ))
    ));
    assert_eq!(
        save,
        Err(super::OptimizerStateCodecError::CompatibilityMismatch(
            "beta_one"
        ))
    );
    assert_eq!(calls.get(), 0);
    assert_eq!(writes.get(), 0);
    assert_eq!(
        dump_state(
            &OptimizerStateBindings::new(&fixture.plan, &target, &fixture.source)?,
            &fixture.current,
            &fixture.initialization_record
        )?,
        bytes
    );
    Ok(())
}
