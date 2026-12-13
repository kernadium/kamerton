use std::cell::Cell;
use std::error::Error;
use std::rc::Rc;

use kamerton_cryptography::sha256_hex;

use crate::configuration::OptimizerVariant;

use super::reset_test_support::{
    CONFIGURATION_SHA256, DeterministicMaterialProvider, ProviderFault, ResetFixture,
    StagedTransaction, staged,
};
use super::{
    OptimizerMomentKind, OptimizerMomentStorageKind, OptimizerParameterSource,
    OptimizerResetCoordinate, OptimizerResetError, OptimizerResetEvent, OptimizerResetEventSlice,
    OptimizerResetSelection, decode_q8_moment_block, reset_state,
};

struct ResetAttempt {
    fixture: ResetFixture,
    coordinates: [OptimizerResetCoordinate; 1],
    calls: Rc<Cell<usize>>,
    writes: Rc<Cell<usize>>,
    provider: DeterministicMaterialProvider,
}

impl ResetAttempt {
    fn adamw32(fault: ProviderFault) -> Result<Self, Box<dyn Error>> {
        let fixture = ResetFixture::new(OptimizerVariant::AdamW32)?;
        let coordinates = [OptimizerResetCoordinate::new(0, 1)];
        let calls = Rc::new(Cell::new(0));
        let writes = Rc::new(Cell::new(0));
        let provider = DeterministicMaterialProvider::new(fixture.plan, fault, Rc::clone(&calls));
        Ok(Self {
            fixture,
            coordinates,
            calls,
            writes,
            provider,
        })
    }

    fn execute(
        &self,
        configuration_sha256: &str,
        fail_completion: bool,
    ) -> Result<Result<super::OptimizerResetCandidate, OptimizerResetError>, Box<dyn Error>> {
        let transaction =
            StagedTransaction::new(&self.fixture.plan, Rc::clone(&self.writes), fail_completion)?;
        Ok(reset_state(
            &self.fixture.plan,
            &self.fixture.configuration,
            configuration_sha256,
            self.fixture.request(&self.coordinates),
            &self.provider,
            staged(transaction),
        ))
    }
}

#[test]
fn should_build_bound_candidate_when_adamw32_reset_is_valid() -> Result<(), Box<dyn Error>> {
    // Given: authenticated nonfresh state, one selected intermediate unit, and staged ports.
    let ResetAttempt {
        fixture,
        coordinates,
        calls,
        writes,
        provider,
    } = ResetAttempt::adamw32(ProviderFault::None)?;
    let transaction = StagedTransaction::new(&fixture.plan, Rc::clone(&writes), false)?;

    // When: reset_state builds one all-or-nothing parameter, state, ledger, and event candidate.
    let candidate = reset_state(
        &fixture.plan,
        &fixture.configuration,
        CONFIGURATION_SHA256,
        fixture.request(&coordinates),
        &provider,
        staged(transaction),
    )?;

    // Then: every mutable domain shares the new generation while update_count does not advance.
    assert_eq!(calls.get(), 1);
    assert!(writes.get() > 0);
    assert_eq!(
        candidate.parameter_source().parameter_generation_id()?,
        candidate.event().post_parameter_generation_id()
    );
    let state = candidate.state_and_ledger().optimizer_state();
    assert_eq!(
        state.parameter_generation_id(),
        candidate.event().post_parameter_generation_id()
    );
    assert_eq!(state.cohort_ages().update_count(), 73);
    let event = candidate.event();
    assert_eq!(
        event.pre_parameter_generation_id(),
        super::reset_test_support::GENERATION_ZERO
    );
    assert_ne!(
        event.post_parameter_generation_id(),
        event.pre_parameter_generation_id()
    );
    assert_eq!(event.selected_slices().len(), 1);
    assert_eq!(
        event.selected_slices()[0]
            .selection()
            .neuron_reset_generation(),
        2
    );
    assert_eq!(
        candidate.event_sha256(),
        sha256_hex(candidate.event_payload())
    );
    assert_eq!(
        candidate.generation_ledger_sha256(),
        sha256_hex(candidate.generation_ledger_payload())
    );
    let ledger_entry = &candidate
        .state_and_ledger()
        .neuron_reset_generation_ledger()
        .entries()[0];
    assert_eq!(ledger_entry.neuron_reset_generation(), 2);
    assert_selected_adam_state(&fixture, state)?;
    assert_reset_parameters(candidate.parameter_source(), &fixture, 1)?;
    assert_eq!(
        fixture.source.parameter_generation_id()?,
        super::reset_test_support::GENERATION_ZERO
    );
    Ok(())
}

fn assert_selected_adam_state(
    fixture: &ResetFixture,
    state: &super::OptimizerState,
) -> Result<(), Box<dyn Error>> {
    let selected_ordinal = state
        .cohort_ages()
        .first_beta_product()
        .iter()
        .position(|value| value.to_bits() == 1.0_f32.to_bits())
        .ok_or("missing reset cohort")?;
    assert_eq!(
        state.cohort_ages().first_beta_product()[selected_ordinal],
        1.0
    );
    assert_eq!(
        state.cohort_ages().second_beta_product()[selected_ordinal],
        1.0
    );
    assert!(
        state
            .cohort_ages()
            .first_beta_product()
            .iter()
            .enumerate()
            .all(|(index, value)| index == selected_ordinal || value.to_bits() == 0.5_f32.to_bits())
    );
    for (index, parameter) in state.parameter_states().iter().enumerate() {
        let descriptor = fixture.plan.descriptor(u64::try_from(index)?)?;
        let first = parameter
            .first_moment()
            .binary32_values()
            .ok_or("adam first")?;
        for (element, value) in first.iter().enumerate() {
            let reset = is_selected_element(&descriptor, u64::try_from(element)?, 1);
            assert_eq!(
                value.to_bits(),
                (if reset { 0.0_f32 } else { 0.5_f32 }).to_bits()
            );
        }
    }
    Ok(())
}

fn assert_reset_parameters(
    source: &dyn OptimizerParameterSource,
    fixture: &ResetFixture,
    intermediate: u64,
) -> Result<(), Box<dyn Error>> {
    for index in 0..fixture.plan.parameter_count() {
        let descriptor = fixture.plan.descriptor(index)?;
        let mut values = vec![f32::NAN; usize::try_from(descriptor.shape().element_count())?];
        source.copy_parameter_block(index, 0, &mut values)?;
        for (element, value) in values.iter().enumerate() {
            let reset = is_selected_element(&descriptor, u64::try_from(element)?, intermediate);
            assert_eq!(*value != 0.0, reset);
        }
    }
    Ok(())
}

fn is_selected_element(
    descriptor: &crate::configuration::ParameterShapeDescriptor,
    element: u64,
    intermediate: u64,
) -> bool {
    let dimensions = descriptor.shape().dimensions();
    match descriptor.graph_role() {
        crate::configuration::GraphParameterRole::BlockUpProjectionWeight
        | crate::configuration::GraphParameterRole::BlockGateProjectionWeight => {
            element / dimensions[1] == intermediate
        }
        crate::configuration::GraphParameterRole::BlockDownProjectionWeight => {
            element % dimensions[1] == intermediate
        }
        _ => false,
    }
}

#[test]
fn should_reencode_complete_intersecting_blocks_when_hybrid_q8_state_is_reset()
-> Result<(), Box<dyn Error>> {
    // Given: two slices that intersect multiple shared q8 blocks.
    let fixture = ResetFixture::new(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;
    let coordinates = [
        OptimizerResetCoordinate::new(0, 0),
        OptimizerResetCoordinate::new(0, 5),
    ];
    let calls = Rc::new(Cell::new(0));
    let writes = Rc::new(Cell::new(0));
    let provider = DeterministicMaterialProvider::new(fixture.plan, ProviderFault::None, calls);

    // When: both slices are reset in one composite transition.
    let candidate = reset_state(
        &fixture.plan,
        &fixture.configuration,
        CONFIGURATION_SHA256,
        fixture.request(&coordinates),
        &provider,
        staged(StagedTransaction::new(&fixture.plan, writes, false)?),
    )?;

    // Then: every selected logical q8 moment is +0 and unselected logical values remain finite.
    let state = candidate.state_and_ledger().optimizer_state();
    assert_eq!(candidate.event().selected_slices().len(), 2);
    for (parameter_index, parameter) in state.parameter_states().iter().enumerate() {
        if parameter.first_moment().storage_kind() != OptimizerMomentStorageKind::BlockwiseQ8 {
            continue;
        }
        let descriptor = fixture.plan.descriptor(u64::try_from(parameter_index)?)?;
        let logical = decode_storage(parameter.first_moment(), OptimizerMomentKind::First)?;
        for (element, value) in logical.iter().enumerate() {
            let selected = coordinates.iter().any(|coordinate| {
                is_selected_element(
                    &descriptor,
                    u64::try_from(element).unwrap_or(u64::MAX),
                    coordinate.intermediate_index(),
                )
            });
            if selected {
                assert_eq!(value.to_bits(), 0);
            } else {
                assert!(value.is_finite());
            }
        }
    }
    Ok(())
}

fn decode_storage(
    storage: &super::OptimizerMomentStorage,
    kind: OptimizerMomentKind,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let codes = storage.blockwise_q8_codes().ok_or("q8 codes")?;
    let scales = storage.blockwise_q8_scales().ok_or("q8 scales")?;
    let mut values = vec![0.0; codes.len()];
    for (block_number, scale) in scales.iter().copied().enumerate() {
        let start = block_number * 256;
        let stop = (start + 256).min(codes.len());
        decode_q8_moment_block(kind, &codes[start..stop], scale, &mut values[start..stop])?;
    }
    Ok(values)
}

#[test]
fn should_refuse_before_provider_when_request_authority_is_forged() -> Result<(), Box<dyn Error>> {
    // Given: a valid state but a foreign configuration digest.
    let attempt = ResetAttempt::adamw32(ProviderFault::None)?;

    // When: reset_state authenticates external authorities in refusal order.
    let observed = attempt.execute(&"e".repeat(64), false)?;

    // Then: no provider call and no staged write occurs.
    assert_eq!(
        observed.err(),
        Some(OptimizerResetError::InvalidAuthority(
            "configuration SHA-256"
        ))
    );
    assert_eq!(attempt.calls.get(), 0);
    assert_eq!(attempt.writes.get(), 0);
    Ok(())
}

#[test]
fn should_refuse_atomically_when_provider_material_is_forged() -> Result<(), Box<dyn Error>> {
    // Given: a provider that returns a foreign PRNG route.
    let attempt = ResetAttempt::adamw32(ProviderFault::WrongRoute)?;

    // When: provider-result authentication fails before transition construction.
    let observed = attempt.execute(CONFIGURATION_SHA256, false)?;

    // Then: private staged parameters and all current values remain untouched.
    assert_eq!(
        observed.err(),
        Some(OptimizerResetError::InvalidMaterial("provider binding"))
    );
    assert_eq!(attempt.calls.get(), 1);
    assert_eq!(attempt.writes.get(), 0);
    assert_eq!(
        attempt.fixture.source.parameter_generation_id()?,
        super::reset_test_support::GENERATION_ZERO
    );
    Ok(())
}

#[test]
fn should_drop_private_candidate_when_transaction_completion_refuses() -> Result<(), Box<dyn Error>>
{
    // Given: valid material and a transaction that fails only after all private writes.
    let attempt = ResetAttempt::adamw32(ProviderFault::None)?;

    // When: transaction completion refuses the candidate.
    let observed = attempt.execute(CONFIGURATION_SHA256, true)?;

    // Then: the operation returns no partial candidate and the borrowed source is unchanged.
    assert_eq!(
        observed.err(),
        Some(OptimizerResetError::ParameterTransaction)
    );
    assert!(attempt.writes.get() > 0);
    assert_eq!(
        attempt.fixture.source.parameter_generation_id()?,
        super::reset_test_support::GENERATION_ZERO
    );
    Ok(())
}

#[test]
fn should_refuse_nonfinite_material_before_any_staged_write() -> Result<(), Box<dyn Error>> {
    // Given: correctly bound provider metadata carrying one NaN binary32 value.
    let attempt = ResetAttempt::adamw32(ProviderFault::NonFinite)?;

    // When: reset-material numeric authentication runs.
    let observed = attempt.execute(CONFIGURATION_SHA256, false)?;

    // Then: NaN is refused before parameter staging.
    assert_eq!(
        observed.err(),
        Some(OptimizerResetError::InvalidMaterial(
            "nonfinite tensor value"
        ))
    );
    assert_eq!(attempt.writes.get(), 0);
    Ok(())
}

#[test]
fn should_match_reconstructed_metadata_when_current_reset_event_is_encoded()
-> Result<(), Box<dyn Error>> {
    // Given: unchanged authored seed/slice/lineage facts. Independent RFC8785/SHA replay first
    // reproduces the exact old record identity, then substitutes only approved semantic maps.
    let representation = kamerton_contracts::v1::OptimizerResetEvent::new(
        kamerton_contracts::v1::OptimizerResetEventValues {
            action_identity_sha256: &"01".repeat(32),
            initialization_event_identity_sha256: &"02".repeat(32),
            policy_identity_sha256: None,
            parameter_seed: "0x0123456789abcdef",
            optimizer_variant_identifier: OptimizerVariant::HybridBlockwiseAdamW8Bit.identifier(),
            pre_parameter_generation_id: &"03".repeat(32),
            post_parameter_generation_id: &"04".repeat(32),
            pre_generation_ledger_sha256: &"08".repeat(32),
            post_generation_ledger_sha256: &"09".repeat(32),
        },
        vec![OptimizerResetEventSlice::new(
            OptimizerResetSelection::new(OptimizerResetCoordinate::new(0, 2), 3, 1),
            "05".repeat(32),
            "06".repeat(32),
            "07".repeat(32),
        )],
    )?;
    let event = OptimizerResetEvent::from_representation(
        representation,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    );

    // When: the Rust closed event codec serializes and hashes the value.
    let payload = kamerton_contracts::v1::encode_optimizer_reset_event(event.representation())?;

    // Then: count/hash match that independently reconstructed metadata; numerical KATs stay exact.
    assert_eq!(payload.len(), 2011);
    assert_eq!(
        sha256_hex(&payload),
        "013818d4ca32b6264d4c042d72ed8db77eeb7ad15b57353fbf69e9b5f67ae5c4"
    );
    assert_ne!(payload.last(), Some(&b'\n'));
    Ok(())
}

#[test]
fn should_bind_name_extent_and_bits_when_reset_slice_is_hashed() {
    // Given: the canonical parameter name and values including negative zero.
    let values = [1.0_f32, -0.0, 0.5];

    // When: the frozen v1 reset-slice domain is hashed.
    let observed = kamerton_contracts::v1::optimizer_reset_slice_sha256(
        "blocks.00000000.up_projection.weight",
        &values,
    );

    // Then: the result matches canonical Python and C#.
    assert_eq!(
        observed,
        "21208f589b8155f31b76338064c310e06454753bab4aa386bea9c4c00417968c"
    );
}

#[test]
fn should_refuse_duplicate_selection_before_materialization() -> Result<(), Box<dyn Error>> {
    // Given: one duplicated coordinate and otherwise valid authorities.
    let fixture = ResetFixture::new(OptimizerVariant::AdamW32)?;
    let coordinates = [
        OptimizerResetCoordinate::new(0, 1),
        OptimizerResetCoordinate::new(0, 1),
    ];
    let calls = Rc::new(Cell::new(0));
    let provider =
        DeterministicMaterialProvider::new(fixture.plan, ProviderFault::None, Rc::clone(&calls));

    // When: canonical selection authentication runs.
    let observed = reset_state(
        &fixture.plan,
        &fixture.configuration,
        CONFIGURATION_SHA256,
        fixture.request(&coordinates),
        &provider,
        staged(StagedTransaction::new(
            &fixture.plan,
            Rc::new(Cell::new(0)),
            false,
        )?),
    );

    // Then: duplicates refuse before PRNG materialization.
    assert_eq!(observed.err(), Some(OptimizerResetError::InvalidSelection));
    assert_eq!(calls.get(), 0);
    Ok(())
}
