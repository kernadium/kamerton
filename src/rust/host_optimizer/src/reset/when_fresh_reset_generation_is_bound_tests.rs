//! Fresh reset generation is the acyclic current-event identity, never a staging or byte surrogate.

use super::reset_test_support::{
    CONFIGURATION_SHA256, DeterministicMaterialProvider, ProviderFault, ResetFixture,
    StagedTransaction, staged,
};
use super::{OptimizerResetCoordinate, OptimizerResetError, reset_state};
use crate::configuration::{OptimizerVariant, neuron_reset_prng_identity};
use kamerton_cryptography::Sha256;
use rstest::rstest;
use std::{cell::Cell, error::Error, rc::Rc};

fn staging_pair(
    fixture: &ResetFixture,
) -> Result<(DeterministicMaterialProvider, StagedTransaction), Box<dyn Error>> {
    let provider = DeterministicMaterialProvider::new(
        fixture.plan,
        ProviderFault::None,
        Rc::new(Cell::new(0)),
    );
    let transaction = StagedTransaction::new(&fixture.plan, Rc::new(Cell::new(0)), false)?;
    Ok((provider, transaction))
}

#[rstest]
#[case::adamw(OptimizerVariant::AdamW32)]
#[case::hybrid(OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_hash_only_omitted_key_projection_when_current_reset_event_is_produced(
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: one authenticated current reset request and its deterministic material provider.
    let fixture = ResetFixture::new(variant)?;
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    let (provider, transaction) = staging_pair(&fixture)?;
    // When: complete material yields a fresh event and the derived generation-bound transaction.
    let candidate = reset_state(
        &fixture.plan,
        &fixture.configuration,
        CONFIGURATION_SHA256,
        fixture.request(&coordinates),
        &provider,
        staged(transaction),
    )?;
    // Then: the exact omitted member—not null or empty—and operative PRNG bytes determine generation.
    let event = candidate.event();
    let payload = std::str::from_utf8(candidate.event_payload())?;
    assert!(payload.contains(neuron_reset_prng_identity()?));
    assert!(!payload.contains("\"prng_decision\""));
    let member = format!(
        ",\"post_parameter_generation_id\":\"{}\"",
        event.post_parameter_generation_id()
    );
    assert_eq!(payload.matches(&member).count(), 1);
    let projection = payload.replace(&member, "");
    assert!(!projection.contains("post_parameter_generation_id"));
    let mut digest = Sha256::new();
    digest.update(b"kamerton:rust_educational:reset-transaction:1\0");
    digest.update(projection.as_bytes());
    assert_eq!(event.post_parameter_generation_id(), digest.finalize_hex());
    assert_eq!(
        candidate.parameter_source().parameter_generation_id()?,
        event.post_parameter_generation_id()
    );
    assert_eq!(
        candidate
            .state_and_ledger()
            .optimizer_state()
            .parameter_generation_id(),
        event.post_parameter_generation_id()
    );
    Ok(())
}

#[rstest]
#[case::reused(true)]
#[case::unrelated(false)]
fn should_refuse_complete_candidate_when_staging_substitutes_a_generation(
    #[case] reused: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: admitted reset inputs and a staging backend substituting a source or unrelated identity.
    let fixture = ResetFixture::new(OptimizerVariant::AdamW32)?;
    let configuration = super::persistence_test_support::admitted_configuration(
        &fixture.plan,
        fixture.configuration,
    )?;
    let bindings =
        super::OptimizerStateBindings::new(&fixture.plan, &configuration, &fixture.source)?;
    let before = super::dump_state(&bindings, &fixture.current, &fixture.initialization_record)?;
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    let (provider, transaction) = staging_pair(&fixture)?;
    // When: native completion compares actual staged generation with the exact fresh event identity.
    let observed = reset_state(
        &fixture.plan,
        &fixture.configuration,
        CONFIGURATION_SHA256,
        fixture.request(&coordinates),
        &provider,
        |_| {
            let wrong = if reused {
                super::reset_test_support::GENERATION_ZERO
            } else {
                super::reset_test_support::GENERATION_ONE
            };
            Ok(Box::new(transaction.with_generation(wrong)))
        },
    );
    // Then: neither substituted identity becomes a completed candidate or changes the original state.
    assert_eq!(
        observed.err(),
        Some(if reused {
            OptimizerResetError::ParameterGenerationUnchanged
        } else {
            OptimizerResetError::InvalidAuthority("derived reset generation")
        })
    );
    assert_eq!(
        super::dump_state(&bindings, &fixture.current, &fixture.initialization_record)?,
        before
    );
    Ok(())
}
