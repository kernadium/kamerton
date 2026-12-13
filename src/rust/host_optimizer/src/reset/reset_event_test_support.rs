//! Real reset candidates and exact byte mutations for saved-event tests.

use super::reset_test_support::{
    CONFIGURATION_SHA256, DeterministicMaterialProvider, ProviderFault, ResetFixture,
    StagedTransaction, staged,
};
use super::{
    OptimizerResetCandidate, OptimizerResetCoordinate, OptimizerResetEvent, PayloadIdentity,
    reset_state,
};
use crate::configuration::OptimizerVariant;
use std::{cell::Cell, error::Error, rc::Rc};

pub(super) struct EventFixture {
    pub(super) reset: ResetFixture,
    pub(super) candidate: OptimizerResetCandidate,
}

pub(super) fn fixture(variant: OptimizerVariant) -> Result<EventFixture, Box<dyn Error>> {
    let reset = ResetFixture::new(variant)?;
    let coordinates = [
        OptimizerResetCoordinate::new(0, 0),
        OptimizerResetCoordinate::new(0, 1),
    ];
    let provider =
        DeterministicMaterialProvider::new(reset.plan, ProviderFault::None, Rc::new(Cell::new(0)));
    let transaction = StagedTransaction::new(&reset.plan, Rc::new(Cell::new(0)), false)?;
    let candidate = reset_state(
        &reset.plan,
        &reset.configuration,
        CONFIGURATION_SHA256,
        reset.request(&coordinates),
        &provider,
        staged(transaction),
    )?;
    Ok(EventFixture { reset, candidate })
}

pub(super) fn replace_field(
    bytes: &[u8],
    field: &str,
    replacement: &str,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let text = std::str::from_utf8(bytes)?;
    let prefix = format!("\"{field}\":");
    let start = text.find(&prefix).ok_or("field")? + prefix.len();
    let rest = &text[start..];
    let count = if let Some(value) = rest.strip_prefix('"') {
        value.find('"').ok_or("closing quote")? + 2
    } else {
        rest.find([',', '}']).ok_or("value end")?
    };
    let mut changed = text.to_owned();
    changed.replace_range(start..start + count, replacement);
    Ok(changed.into_bytes())
}

pub(super) fn event_values(
    event: &OptimizerResetEvent,
) -> kamerton_contracts::v1::OptimizerResetEventValues<'_> {
    kamerton_contracts::v1::OptimizerResetEventValues {
        action_identity_sha256: event.action_identity_sha256(),
        initialization_event_identity_sha256: event.initialization_event_identity_sha256(),
        policy_identity_sha256: event.policy_identity_sha256(),
        parameter_seed: event.parameter_seed(),
        optimizer_variant_identifier: event.optimizer_variant().identifier(),
        pre_parameter_generation_id: event.pre_parameter_generation_id(),
        post_parameter_generation_id: event.post_parameter_generation_id(),
        pre_generation_ledger_sha256: event.pre_generation_ledger_sha256(),
        post_generation_ledger_sha256: event.post_generation_ledger_sha256(),
    }
}

pub(super) fn with_modified_event<'event>(
    event: &'event OptimizerResetEvent,
    mutate: impl FnOnce(
        &mut kamerton_contracts::v1::OptimizerResetEventValues<'event>,
        &mut OptimizerVariant,
    ),
) -> Result<OptimizerResetEvent, Box<dyn Error>> {
    let mut variant = event.optimizer_variant();
    let mut values = event_values(event);
    mutate(&mut values, &mut variant);
    values.optimizer_variant_identifier = variant.identifier();
    let representation =
        kamerton_contracts::v1::OptimizerResetEvent::new(values, event.selected_slices().to_vec())?;
    Ok(OptimizerResetEvent::from_representation(
        representation,
        variant,
    ))
}

pub(super) fn foreign_generation_event(
    base: &OptimizerResetEvent,
    foreign: bool,
) -> Result<(OptimizerResetEvent, Vec<u8>, PayloadIdentity), Box<dyn Error>> {
    let foreign_generation = "f".repeat(64);
    let event = if foreign {
        with_modified_event(base, |values, _| {
            values.post_parameter_generation_id = &foreign_generation;
        })?
    } else {
        base.clone()
    };
    let bytes = kamerton_contracts::v1::encode_optimizer_reset_event(event.representation())?;
    let identity = PayloadIdentity::from_bytes(&bytes)?;
    Ok((event, bytes, identity))
}
